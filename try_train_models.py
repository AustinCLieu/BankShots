import os; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from train import load, make_dataset, build_cnn, build_transformer

d = load("val")
for kind, build in [("cnn", build_cnn), ("transformer", build_transformer)]:
    model = build()
    x, y = next(iter(make_dataset(d, kind)))
    out = model(x)                      # run one batch through the (untrained) model
    print(f"{kind:12s} params={model.count_params():,}  "
          f"hit out {tuple(out['hit'].shape)}  bounce out {tuple(out['bounce'].shape)}")