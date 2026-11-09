import os; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from train import load, make_dataset

d = load("val")
print("val shots:", len(d["hit"]), " scenes:", len(d["B"]))
print("bounce classes present:", sorted(set(d["bclass"].tolist())))

for kind in ["cnn", "transformer"]:
    x, y = next(iter(make_dataset(d, kind)))
    print(f"\n{kind} batch:")
    for k, v in x.items():
        print(f"  input  {k:6s} {tuple(v.shape)}")
    for k, v in y.items():
        print(f"  label  {k:6s} {tuple(v.shape)}")

x, _ = next(iter(make_dataset(d, "cnn")))
print("\nray channel lit pixels in first image:", int(x["img"][0, :, :, 3].numpy().sum()))