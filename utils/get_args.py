import argparse

def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--k-bit", type=int, default=16, help="length of multi-bit hash codes.")
    parser.add_argument("--activation", type=str, default="gelu")
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--res-mlp-layers", type=int, default=2, help="the number of ResMLP blocks.")

    parser.add_argument("--valid-freq", type=int, default=10, help="To valid every $valid-freq$ epochs.")
    parser.add_argument("--rank", type=int, default=0, help="GPU rank")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--clip-lr", type=float, default=1e-5, help="learning rate for CLIP.")
    parser.add_argument("--lr", type=float, default=0.001, help="learning rate for the hash model.")

    parser.add_argument("--is-train", action="store_true")
    parser.add_argument("--hyper-quan", type=float, default=1e-2, help="weight of the quantization loss.")
    parser.add_argument("--hyper-triplet", type=float, default=50, help="weight of the triplet loss.")
    parser.add_argument("--frontdoor-prototype-momentum", type=float, default=0.9,
                        help="EMA momentum for dataset-level label prototypes.")
    parser.add_argument("--frontdoor-mediator-temperature", type=float, default=0.07,
                        help="temperature for feature-prototype soft mediator assignment.")
    # Image intervention branch.
    parser.add_argument("--frontdoor-img-intervention-mix-strength", type=float, default=0.3)
    parser.add_argument("--frontdoor-img-intervention-triplet-weight", type=float, default=50.0)
    parser.add_argument("--frontdoor-img-intervention-triplet-margin", type=float, default=0.3)
    parser.add_argument("--frontdoor-img-intervention-quant-weight", type=float, default=1e-2)

    # Text intervention branch.
    parser.add_argument("--frontdoor-txt-intervention-mix-strength", type=float, default=0.3)
    parser.add_argument("--frontdoor-txt-intervention-triplet-weight", type=float, default=50.0)
    parser.add_argument("--frontdoor-txt-intervention-triplet-margin", type=float, default=0.3)
    parser.add_argument("--frontdoor-txt-intervention-quant-weight", type=float, default=1e-2)

    parser.add_argument("--triplet-margin", type=float, default=0.3, help="margin of the triplet loss.")
    parser.add_argument("--clip-path", type=str, default="/home/hrc/DCHMT_ours/ViT-B-32.pt", help="pretrained clip path.")
    parser.add_argument("--dataset", type=str, default="coco", help="choose from [coco, flickr25k, nuswide,iaprtc12]")
    parser.add_argument("--query-num", type=int, default=5000)
    parser.add_argument("--train-num", type=int, default=10000)

    parser.add_argument("--pretrained", type=str, default="", help="pretrained model path.")
    parser.add_argument("--index-file", type=str, default="index.mat")
    parser.add_argument("--caption-file", type=str, default="caption.mat")
    parser.add_argument("--label-file", type=str, default="label.mat")
    parser.add_argument("--max-words", type=int, default=32)
    parser.add_argument("--resolution", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--result-name", type=str, default="result", help="result dir name.")
    parser.add_argument("--save-dir", type=str, default=None, help="directory for model and retrieval outputs.")

    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--split-seed", type=int, default=1,
                        help="NumPy seed for the query/train/retrieval split, independent of --seed.")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-proportion", type=float, default=0.025,
                        help="Proportion of training to perform learning rate warmup.")

    args = parser.parse_args()

    import datetime
    _time = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    if not args.is_train:
        _time += "_test"

    if args.save_dir is None:
        args.save_dir = f"./{args.result_name}/{args.dataset}_{args.k_bit}/{_time}"

    return args
