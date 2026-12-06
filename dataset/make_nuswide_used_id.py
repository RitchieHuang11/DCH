import os
import numpy as np

root_dir = "/home/hrc/datasets/cross_modal/nuswide"
PATH = os.path.join(root_dir, "AllLabels")
label_file = os.listdir(PATH)

list_index = {}
class_label = {}
id_ = 0
for item in label_file:
    path = os.path.join(PATH, item)
    count = 0
    with open(path, "r") as f:
        for line in f:
            if line.strip() == "1":
                count += 1
    if count < 5000:
        continue
    list_index.update({item: count})
    class_label.update({item: id_})
    id_ += 1

num_list = list(zip(list_index.values(), list_index.keys()))
num_list.sort()
print(num_list[::-1][: 10])
with open("nuswide-10k.txt", 'w') as f:
    for item in num_list[::-1][:10]:
        f.write(item[1] + "\n")

print(list_index)
print(len(list_index))

labels = np.zeros([269648, len(list_index)], dtype=np.int8)

for item in list_index:
    path = os.path.join(PATH, item)
    with open(path) as f:
        for i, val in enumerate(f):
            labels[i][class_label[item]] = 1 if val.strip() == "1" else 0

not_used_id = []
for i, line in enumerate(labels):
    if line.sum() == 0:
        not_used_id.append(i)

print(269648 - len(not_used_id))
with open("used_label.txt", "w") as f:
    for item in class_label:
        f.write(item + "\n")

with open("not_used_id.txt", "w") as f:
    for item in not_used_id:
        f.write(str(item) + "\n")