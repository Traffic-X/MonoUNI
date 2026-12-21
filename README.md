## MonoUNI: A Unified Vehicle and Infrastructure-side Monocular 3D Object Detection Network with Sufficient Depth Clues

:fire::fire:**[NeurIPS 2023]** The official implementation of the paper "[MonoUNI: A Unified Vehicle and Infrastructure-side Monocular 3D Object Detection Network with Sufficient Depth Clues](https://openreview.net/pdf?id=v2oGdhbKxi)"

:fire::fire:| [Paper](https://openreview.net/pdf?id=v2oGdhbKxi) | [MonoUNI微信解读](https://mp.weixin.qq.com/s/NpLjZT2yuiV-dhIyTcdYRw)

 <div align=center> <img title='MonoUNI' src="imgs/MonoUNI_Poster.png"> </div>

## Introduction
In this paper, by taking into account thediversity of pitch angles and focal lengths, we propose a unified optimization targetnamed normalized depth, which realizes the unification of 3D detection problemsfor the two sides. Furthermore, to enhance the accuracy of monocular 3D detection,3D normalized cube depth of obstacle is developed to promote the learning ofdepth information.  We posit that the richness of depth clues is a pivotal factorimpacting the detection performance on both the vehicle and infrastructure sides. Aricher set of depth clues facilitates the model to learn better spatial knowledge, andthe 3D normalized cube depth offers sufficient depth clues. Extensive experimentsdemonstrate the effectiveness of our approach.  Without introducing any extrainformation, our method, named MonoUNI, achieves state-of-the-art performanceon five widely used monocular 3D detection benchmarks, including Rope3D and DAIR-V2X-I for the infrastructure side, KITTI and Waymo for the vehicle side,and nuScenes for the cross-dataset evaluation.

## News
- [x] ***[20231016]*** create repo
- [x] ***[20240314]*** create reporelease Rope3D dataset which is merged into 4 categries and do ROI filter for eval
- [x] ***[20240315]*** release 3D Cube Depth data proposed by MonoUNI (contained in Rope3D dataset together)
- [x] ***[20240326]*** release init train/val code
- [x] ***[20240326]*** release MonoUNI checkpoint on Rope3D
- [x] ***[20240326]*** support Rope3D dataset
- [ ] support DAIR-V2X-I dataset
- [ ] support KITTI dataset

## Installation
a. Clone this repository.
~~~
git clone https://github.com/Traffic-X/MonoUNI
~~~

b. Install the dependent libraries as follows:
* Create a new env with conda
~~~
conda create -n rope3d python=3.8
~~~

* Activate the env
~~~
conda activate rope3d
~~~

* Install the dependent python libraries:
~~~
pip install torch==1.5.0 torchvision==0.6.0 numpy==1.23.5 numba==0.58.1 scikit-image==0.21.0 opencv-python==3.4.10.37 tqdm==4.65.0 matplotlib==3.7.1 protobuf==4.22.1 pyyaml==6.0
~~~

## Dataset
- [x] Download the official Rope3D dataset from [**Baidu Netdisk**](https://pan.baidu.com/s/1Tt014qMNcDxAMCkEWH_EZQ?pwd=d1yd) or [**Hugging Face**](https://huggingface.co/datasets/JiaJinrang/MonoUNI/resolve/main/Rope3D_data.tar.gz).
    ~~~
    tar -zxvf Rope3D_data.tar.gz
    ~~~
    The directory will be as follows:  
    Rope3D_data  
    ├── box3d_depth_dense  
    ├── calib  
    ├── denorm  
    ├── extrinsics  
    ├── image_2  
    ├── ImageSets  
    ├── label_2  
    ├── label_2_4cls_filter_with_roi_for_eval  
    └── label_2_4cls_for_train  

- [ ] Support the DAIR-V2X-I dataset
- [ ] Support the KITTI dataset

## Train
- [x] Rope3D dataset 

    modify the 'root_dir' in config.yaml, use your own path to the downloaded 'Rope3D_data'
    ~~~
    bash train.sh
    ~~~
- [ ] DAIR-V2X-I dataset
- [ ] KITTI dataset

## Eval
- [x] Rope3D dataset  

    [Download the checkpoint and configuration together](#weight). Set `dataset.root_dir` and `tester.resume_model` in [lib/config.yaml](lib/config.yaml), or use the downloaded configuration with `--config` as shown below. By default, the evaluator reports Car and Big Vehicle separately. To evaluate a single class, pass `--eval-classes`.

    ~~~bash
    bash eval.sh                             # Car and Big Vehicle
    bash eval.sh --eval-classes big_vehicle  # Big Vehicle only
    bash eval.sh --eval-classes car          # Car only
    ~~~

    Each run prints AP3D (R40) and RopeScore at IoU 0.50 for Easy, Moderate and Hard. It writes `scores.json` and the detailed AP results in `metrics.json` under `tester.out_dir` (default `output/rope3d_eval`). A new run in the same directory replaces both files.

    RopeScore combines AP3D (80%) with the mean of ACS, AOS, AAS and AGS (20%), both expressed as percentages. The four similarities are computed once per class across matched detections. If there are no matches, RopeScore is reported as `N/A` (`null` in JSON).

- [ ] DAIR-V2X-I dataset
- [ ] KITTI dataset

## Weight
~~Download the checkpoint (Rope3D) from [**here**](https://pan.baidu.com/s/13H8CJzwuDISGR4q6MRg3sg?pwd=g86j)~~ (link expired)

**Recommended** — Download the retrained Rope3D checkpoint (epoch 150) and its original configuration together from [Hugging Face](https://huggingface.co/JiaJinrang/MonoUNI). From the repository root, run

```bash
bash download_weights.sh
```

The [script](download_weights.sh) uses `curl` and verifies both files with SHA-256. It saves them in `checkpoints/`, skips verified files and leaves `lib/config.yaml` untouched. To choose a different directory, run `bash download_weights.sh /path/to/weights`.

To evaluate with the downloaded settings, copy `checkpoints/config.yaml` to `checkpoints/eval.yaml`. In that copy, set `dataset.root_dir` to your extracted `Rope3D_data` directory and `tester.resume_model` to `checkpoints/monouni_rope3d_retrained_epoch_150.pth`. Then run

```bash
bash eval.sh --config checkpoints/eval.yaml
```

For manual downloads, get both the [checkpoint](https://huggingface.co/JiaJinrang/MonoUNI/resolve/main/monouni_rope3d_retrained_epoch_150.pth) and [config.yaml](https://huggingface.co/JiaJinrang/MonoUNI/resolve/main/config.yaml). [SHA-256 checksums](https://huggingface.co/JiaJinrang/MonoUNI/resolve/main/SHA256SUMS) are available for both files.

### Rope3D validation results

We evaluated the released checkpoint on all 13,503 validation images and compared it with Tables 2 and 4 of the [paper](https://openreview.net/pdf?id=v2oGdhbKxi).

| Class | Metric | Paper | Retrained |
| --- | --- | ---: | ---: |
| Car | AP3D (R40) | 92.45 | **93.02** |
| Car | RopeScore | 92.63 | **93.07** |
| Big Vehicle | AP3D (R40) | 76.30 | **76.68** |
| Big Vehicle | RopeScore | 79.20 | **79.46** |

### Experimental setup

We used the training hyperparameters in [lib/config.yaml](lib/config.yaml) unchanged. Only file and directory paths changed in the configuration.

- **Data and model** — Rope3D homologous split (31,506 training images), four classes, ImageNet-pretrained DLA-34 and 960 × 512 inputs.
- **Training** — 150 epochs on 4 A100 GPUs with 8 images per GPU. We used Adam with a base learning rate of 0.00125, weight decay of 0.00001, a 5-epoch cosine warmup and the configured decay milestones of 90 and 120. This run followed the public training script with a global batch size of 32.
- **Runtime** — We adapted distributed training and data loading for PyTorch 2.1 and CUDA 11.8, with TF32 disabled.
- **Evaluation** — We used ROI filtering, a confidence threshold of 0.2 and IoU 0.50. The retrained results use the Moderate column. The original [Rope3D paper](https://openaccess.thecvf.com/content/CVPR2022/papers/Ye_Rope3D_The_Roadside_Perception_Dataset_for_Autonomous_Driving_and_Monocular_CVPR_2022_paper.pdf#page=6) does not specify a difficulty column. [Full evaluation results](https://huggingface.co/JiaJinrang/MonoUNI/blob/main/scores.json)

## citation
If you find MonoUNI useful in your research, please consider giving a star ⭐ and citing:
~~~
@article{jinrang2023monouni,
  title={Monouni: A unified vehicle and infrastructure-side monocular 3d object detection network with sufficient depth clues},
  author={Jinrang, Jia and Li, Zhenjia and Shi, Yifeng},
  journal={Advances in Neural Information Processing Systems},
  volume={36},
  pages={11703--11715},
  year={2023}
}
~~~
## Acknowledgements
Many thanks to following codes that help us a lot in building this codebase:
- [GUPNet](https://github.com/SuperMHP/GUPNet/tree/main) 
- [DID-M3D](https://github.com/SPengLiang/DID-M3D)
- [MonoLSS](https://github.com/Traffic-X/MonoLSS)
- [BEVHeight](https://github.com/ADLab-AutoDrive/BEVHeight)


