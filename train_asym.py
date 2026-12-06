# REVIEW-STAGE PARTIAL SOURCE: core training methods are intentionally omitted.
from hash_model import Ours
import time

import os
import torch
from torch.utils.data import DataLoader
import scipy.io as scio
import torch.nn.functional as F
from optimization import BertAdam
from utils.calc_utils import calc_map_k
from load_data import generate_dataset
from utils import get_logger
from loss import triplet_loss
dataset_root_path = "./dataset"

class TrainerAsym:
    def __init__(self, args):

        self.args = args
        torch.random.manual_seed(seed=self.args.seed)
        os.makedirs(self.args.save_dir, exist_ok=True)
        self._init_writer()

        self.logger.info('Start logging...')

        if self.args.is_train:
            log_str_args = "\n"
            for para in self.args.__dict__:
                log_str_args += " " * (40 - len(para)) + str(para) + "=" + str(self.args.__dict__[para]) + "\n"
            self.logger.info(log_str_args)
        else:
            self.logger.info(f"pretrained: {self.args.pretrained}")

        self.rank = self.args.rank  # gpu rank

        self._init_dataset()
        self._init_model()

        self.best_avg_map = 0
        self.best_epoch = 0

        self.logger.info("Train dataset len: {}".format(len(self.train_loader.dataset)))


        self.device = torch.device("cuda", self.rank)
        self.run()

    def run(self):
        if self.args.is_train:
            self.train()
        else:
            self.test()

    def _init_writer(self):
        self.logger = get_logger(os.path.join(self.args.save_dir, "train.log" if self.args.is_train else "test.log"))

        with open(os.path.join(self.args.save_dir, "description.txt"), 'w') as f:
            f.close()

    def _init_model(self):
        self.logger.info("init model.")
        self.logger.info("Using ViT & GPT2...")

        self.model = Ours(args=self.args).to(self.rank)
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"Total parameters: {total_params / 1e6:.2f}M")

        if self.args.pretrained != "" and os.path.exists(self.args.pretrained):
            self.logger.info(f"load pretrained model at {self.args.pretrained}")
            state = torch.load(self.args.pretrained, map_location=f"cuda:{self.rank}")
            state.pop("hash.prototype_classifier.weight", None)
            self.model.load_state_dict(state)

        self.model.float()
        self.optimizer = BertAdam(
            [
                {'params': self.model.clip.parameters(), 'lr': self.args.clip_lr},
                {'params': self.model.hash.parameters(), 'lr': self.args.lr},
            ],
            lr=self.args.lr,
            warmup=self.args.warmup_proportion, schedule='warmup_cosine',
            b1=0.9, b2=0.98, e=1e-6, t_total=len(self.train_loader) * self.args.epochs,
            weight_decay=self.args.weight_decay, max_grad_norm=1.0)

    def _init_dataset(self):
        self.logger.info("init dataset.")
        self.logger.info(f"Using {self.args.dataset} dataset...")

        global dataset_root_path
        self.args.index_file = os.path.join(dataset_root_path, self.args.dataset, self.args.index_file)
        self.args.caption_file = os.path.join(dataset_root_path, self.args.dataset, self.args.caption_file)
        self.args.label_file = os.path.join(dataset_root_path, self.args.dataset, self.args.label_file)

        train_data, query_data, retrieval_data = generate_dataset(
            captionFile=self.args.caption_file,
            indexFile=self.args.index_file,
            labelFile=self.args.label_file,
            maxWords=self.args.max_words,
            imageResolution=self.args.resolution,
            query_num=self.args.query_num,
            train_num=self.args.train_num,
            seed=self.args.split_seed,
        )
        self.train_labels = train_data.get_all_label().float()
        self.query_labels = query_data.get_all_label().float()
        self.retrieval_labels = retrieval_data.get_all_label().float()

        self.args.retrieval_num = len(self.retrieval_labels)

        self.args.num_class = self.query_labels.shape[1]
        self.logger.info(f"query shape: {self.query_labels.shape}")
        self.logger.info(f"retrieval shape: {self.retrieval_labels.shape}")

        self.train_loader = DataLoader(
            dataset=train_data,
            batch_size=self.args.batch_size,
            num_workers=self.args.num_workers,
            pin_memory=False,
            shuffle=True
        )
        self.query_loader = DataLoader(
            dataset=query_data,
            batch_size=self.args.batch_size,
            num_workers=self.args.num_workers,
            pin_memory=False,
            shuffle=True
        )
        self.retrieval_loader = DataLoader(
            dataset=retrieval_data,
            batch_size=self.args.batch_size,
            num_workers=self.args.num_workers,
            pin_memory=False,
            shuffle=True
        )

    def change_state(self, mode):
        if mode == "train":
            self.model.train()
        elif mode == "valid":
            self.model.eval()

    def train_epoch(self, epoch):
        self.change_state(mode="train")
        self.logger.info("\n\n\n")
        self.logger.info(
            "####################### Train epochs: %d/%d #######################" % (epoch, self.args.epochs))
        epoch_avg_loss_dict = {'all_loss': 0}

        for image, text, key_padding_mask, label, _ in self.train_loader:

            image = image.float().to(self.rank, non_blocking=True)
            label = label.float().to(self.rank, non_blocking=True)
            text = text.to(self.rank, non_blocking=True)

            key_padding_mask = key_padding_mask.to(self.rank, non_blocking=True)
            output_dict = self.model(image, text, key_padding_mask, epoch, label)
            losses = self.compute_loss(output_dict, label)
            loss = sum(losses.values())
            for key, value in losses.items():
                epoch_avg_loss_dict[key] = epoch_avg_loss_dict.get(key, 0) + value.detach()
            epoch_avg_loss_dict['all_loss'] += loss.detach()
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        self.logger.info(f">>>>>> [{epoch}/{self.args.epochs}] "
                         f"all loss: {epoch_avg_loss_dict['all_loss'] / len(self.train_loader)}\n")

    def train(self):
        self.logger.info("Start train...")
        total_train_spend_time = 0
        for epoch in range(self.args.epochs):
            time1 = time.time()
            self.train_epoch(epoch)

            time2 = time.time()
            spend_time = int(time2 - time1)
            total_train_spend_time += spend_time
            self.logger.info(
                f"{self.args.dataset}_{self.args.k_bit}. Train epoch [{epoch}], "
                f"spend {spend_time // 60} min, {spend_time % 60} sec")

            if (epoch + 1) % self.args.valid_freq == 0:
                self.valid(epoch)

            time3 = time.time()
            spend_time = int(time3 - time2)
            self.logger.info(
                f"{self.args.dataset}_{self.args.k_bit}. Valid epoch [{epoch}], "
                f"spend {spend_time // 60} min, {spend_time % 60} sec")

        self.logger.info(f">>>>>>> FINISHED {self.args.dataset}_{self.args.k_bit}. <<<<<<<")
        self.logger.info(f"Best epoch: {self.best_epoch}, best avg_mAP: {self.best_avg_map}")
        self.logger.info(f"The total training time: {total_train_spend_time} sec")

    def valid(self, epoch):
        self.logger.info("\n")
        self.logger.info(" Valid: %d/%d " % (epoch, self.args.epochs))
        self.change_state(mode="valid")

        qi_dict, qt_dict, q_encoder_time = self.get_code(self.query_loader, self.args.query_num)
        ri_dict, rt_dict, r_encoder_time = self.get_code(self.retrieval_loader, self.args.retrieval_num)
        total_encoder_time = q_encoder_time + r_encoder_time
        _map_epoch = 0

        _k_ = None
        q_i = qi_dict
        q_t = qt_dict

        r_i = ri_dict
        r_t = rt_dict

        mAPi2t = calc_map_k(q_i.to(self.device), r_t.to(self.device), self.query_labels.to(self.device),
                            self.retrieval_labels.to(self.device), _k_).item()
        mAPt2i = calc_map_k(q_t.to(self.device), r_i.to(self.device), self.query_labels.to(self.device),
                            self.retrieval_labels.to(self.device), _k_).item()
        self.logger.info(f"{self.args.k_bit} bit: MAP(i->t): {round(mAPi2t, 5)}, MAP(t->i): {round(mAPt2i, 5) }")
        _map_epoch = (mAPi2t+mAPt2i)/2.
        self.logger.info(f">>>>>> [{epoch}/{self.args.epochs}]")
        self.logger.info(f"Avg mAP: {round(_map_epoch, 5)}")
        self.logger.info(f"q_encoder_time: {q_encoder_time}")
        self.logger.info(f"r_encoder_time: {r_encoder_time}")
        self.logger.info(f"total_encoder_time: {total_encoder_time}")

        if _map_epoch > self.best_avg_map:
            self.best_epoch = epoch
            self.best_avg_map = _map_epoch
            self.logger.info("$$$$$$$$$$$$$$$$$$$$ Best avg maps. $$$$$$$$$$$$$$$$$$$$$$$$")
            self.save_model(epoch)
            _file_name = "Ours-" + self.args.dataset + "-" + str(self.args.k_bit) + ".mat"
            self.save_mat(qi_dict, qt_dict, ri_dict, rt_dict, _file_name)

        self.logger.info(f"Best epoch: {self.best_epoch}, best avg_mAP: {round(self.best_avg_map, 5)}")

    def compute_loss(self, output_dict, label):
        # Withheld in this review-stage partial source; full code is planned after acceptance.
        raise NotImplementedError("Full DCH training is unavailable in this partial source.")

    def quantization_loss_2(self, hash_feature, B):
        return F.mse_loss(hash_feature, B, reduction='sum') / (hash_feature.shape[0]) / hash_feature.shape[1]

    def get_code(self, data_loader, length: int):

        ibuf = torch.empty(length, self.args.k_bit, dtype=torch.float).to(self.device)
        tbuf = torch.empty(length, self.args.k_bit, dtype=torch.float).to(self.device)

        encoder_time = 0
        for image, text, key_padding_mask, label, index in data_loader:
            key_padding_mask = key_padding_mask.to(self.rank, non_blocking=True)
            start_encoder_time = time.time()
            index = index.numpy()
            image = image.to(self.rank, non_blocking=True)
            text = text.to(self.rank, non_blocking=True)
            output_dict = self.model(image, text, key_padding_mask)
            img_cls_hash = output_dict['img_cls_hash'].detach()
            txt_cls_hash = output_dict['txt_cls_hash'].detach()
            encoder_time += (time.time() - start_encoder_time)
            ibuf[index, :] = torch.sign(img_cls_hash)
            tbuf[index, :] = torch.sign(txt_cls_hash)
        return ibuf, tbuf, encoder_time

    def save_model(self, epoch):
        torch.save(self.model.state_dict(), os.path.join(self.args.save_dir, "model.pth"))

    def save_mat(self, query_img, query_txt, retrieval_img, retrieval_txt, fname='XXX'):

        save_dir = os.path.join(self.args.save_dir, "PR_curve")
        os.makedirs(save_dir, exist_ok=True)

        query_img = query_img.cpu().detach().numpy()
        query_txt = query_txt.cpu().detach().numpy()
        retrieval_img = retrieval_img.cpu().detach().numpy()
        retrieval_txt = retrieval_txt.cpu().detach().numpy()
        query_labels = self.query_labels.cpu().detach().numpy()
        retrieval_labels = self.retrieval_labels.cpu().detach().numpy()

        result_dict = {
            'q_img': query_img,
            'q_txt': query_txt,
            'r_img': retrieval_img,
            'r_txt': retrieval_txt,
            'q_l': query_labels,
            'r_l': retrieval_labels
        }

        scio.savemat(os.path.join(save_dir, fname), result_dict)


    def test(self):
        if self.args.pretrained == "" or self.args.pretrained == "MODEL_PATH":
            self.logger.error("test step must load a model! please set the --pretrained argument.")
            raise RuntimeError("test step must load a model! please set the --pretrained argument.")

        self.change_state(mode="valid")

        qi_dict, qt_dict, q_encoder_time = self.get_code(self.query_loader, self.args.query_num)
        ri_dict, rt_dict, r_encoder_time = self.get_code(self.retrieval_loader, self.args.retrieval_num)

        _map_epoch = 0

        _k_ = None
        q_i = qi_dict
        q_t = qt_dict

        r_i = ri_dict
        r_t = rt_dict

        mAPi2t = calc_map_k(q_i.to(self.device), r_t.to(self.device), self.query_labels.to(self.device),
                            self.retrieval_labels.to(self.device), _k_).item()
        mAPt2i = calc_map_k(q_t.to(self.device), r_i.to(self.device), self.query_labels.to(self.device),
                            self.retrieval_labels.to(self.device), _k_).item()
        self.logger.info(f"{self.args.k_bit} bit: MAP(i->t): {mAPi2t}, MAP(t->i): {mAPt2i}")
        _map_epoch = (mAPi2t+mAPt2i)/2.
        self.logger.info(f"avg mAP: {round(_map_epoch, 5)}")
        _file_name = "Ours-" + self.args.dataset + "-" + str(self.args.k_bit) + ".mat"
        self.save_mat(qi_dict, qt_dict, ri_dict, rt_dict, _file_name)
        self.logger.info(">>>>>> Save *.mat data! Exit...")
