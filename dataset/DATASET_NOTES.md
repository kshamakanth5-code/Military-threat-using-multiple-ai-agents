# Object detection dataset

YOLO images and labels are under `images/{train,val,test}` and `labels/{train,val,test}`. Use `data.yaml` with Ultralytics. `annotations.jsonl` contains the requested `object_name`, `object_category`, normalized `bounding_box`, and `image_id` for each positive annotation.

The local labeled sources support only knife, sword, handgun, automatic rifle, shotgun, submachine gun, and sniper rifle. Existing `Normal Class` CCTV sequences are included as negative examples with empty label files; entire sequences stay within one split.

Coverage limitation: local data has no ground-truth boxes for ordinary objects such as phones, bottles, books, scissors, or most of the requested taxonomy (including broken glass and razor blades). Those classes are not assigned fabricated labels. This prepared local dataset does not yet cover the full requested taxonomy; add licensed, accurately annotated normal-object and additional dangerous-object sources before training a detector for all requested classes.
