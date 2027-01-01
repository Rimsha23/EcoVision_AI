"""Measure the trained model on the test images.  Run:  python evaluate.py"""
import config
from detect import load_model

if __name__ == "__main__":
    model = load_model(use_custom=True)
    split = "test" if (config.DATA_YAML.parent / "test" / "images").exists() else "val"
    m = model.val(data=str(config.DATA_YAML), split=split, workers=0,
                  project=str(config.OUTPUTS_DIR / "evaluation"), name="run")
    print(f"Precision: {m.box.mp:.3f}\nRecall:    {m.box.mr:.3f}")
    print(f"mAP50:     {m.box.map50:.3f}\nmAP50-95:  {m.box.map:.3f}")
