# Mind the Gap

**An Empirical Study on the Practicality of Multimodal Failure Diagnosis and Root-Cause Localization**

This repository is being assembled by the authors. The evaluated code, data processing scripts and results are pending upload.

**课题组成员请先阅读 [中文上传说明](CONTRIBUTING.md)**，然后点击下方对应目录。

| Component | What belongs here |
| --- | --- |
| [Methods](methods/) | Nine evaluated implementations, their configurations and run instructions |
| [Dataset sources](datasets/) | Original data locations, version notes and checksums |
| [Preprocessing](preprocessing/) | Conversion, filtering, label corrections and validation |
| [Research questions](experiments/) | Analysis scripts, results and figure generation by research question |

### Intended reproduction order

1. Identify the data releases used for the study in the dataset index.
2. Run each dataset's preprocessing steps and compare the retained event counts with Table 3.
3. Run the relevant methods with the documented modality settings.
4. Follow the instructions for each research question to reproduce the reported analyses.

The counts in the dataset index are manuscript targets. Verify them against the uploaded scripts before release.
