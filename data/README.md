# Data

No data are redistributed here. For skill assessment, get the I3D features and the annotations from the
[EgoExoLearn](https://github.com/OpenGVLab/EgoExoLearn) release and arrange them as follows.

```text
data/skill_benchmark_i3d/release_feature_ego_i3d/<clip>.npz
data/skill_benchmark_i3d/release_feature_exo_i3d/{06,18,20,131415}/<clip>.npz
data/skill_annotations/skill_train.txt      # one pair per line: better clip, worse clip
data/skill_annotations/skill_val.txt        # the released evaluation pairs, used as the test set
```

Other locations can be passed with `--data` and `--annotations`.
