import inspect
from ultralytics.data.augment import RandomPerspective
from ultralytics.utils.instance import Instances

print("RandomPerspective.__call__ source:")
print(inspect.getsource(RandomPerspective.__call__))

print("\nRandomPerspective.apply_bboxes source:")
if hasattr(RandomPerspective, "apply_bboxes"):
    print(inspect.getsource(RandomPerspective.apply_bboxes))
else:
    print("No apply_bboxes method")

print("\nInstances.scale source:")
if hasattr(Instances, "scale"):
    print(inspect.getsource(Instances.scale))
else:
    print("No scale method")

print("\nInstances.denormalize source:")
print(inspect.getsource(Instances.denormalize))

print("\nInstances.normalize source:")
if hasattr(Instances, "normalize"):
    print(inspect.getsource(Instances.normalize))
else:
    print("No normalize method")

print("\nMinimal one-box diagnostic:")
import numpy as np

size = 800
image = np.zeros((size, size, 3), dtype=np.uint8)
instances = Instances(
    bboxes=np.array([[0.5, 0.5, 0.01, 0.01]], dtype=np.float32),
    bbox_format="xywh",
    normalized=True,
)
labels = {
    "img": image,
    "instances": instances,
    "cls": np.array([[0]], dtype=np.float32),
}
print("before:", labels["instances"].bboxes.copy())
print("before normalized:", labels["instances"].normalized)

transform = RandomPerspective(
    degrees=0.0,
    translate=0.0,
    scale=0.0,
    shear=0.0,
    perspective=0.0,
    size=(size, size),
)
result = transform(labels)
print("after:", result["instances"].bboxes)
print("after normalized:", result["instances"].normalized)
print("image shape:", result["img"].shape)
