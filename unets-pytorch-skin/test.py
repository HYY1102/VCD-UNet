import os
from PIL import Image
import os.path as osp
from tqdm import tqdm
import numpy as np
from scipy.ndimage import distance_transform_edt
from model_data_inference.unet_origin import Unet_Origin_Inference
from utils.utils_metrics import compute_mIoU, show_results

# 配置参数
DATASET_PATH = "../new_data"
MODEL_PATH = "runs/original_unet/epoch050-loss0.030.pth"
LABELS_SAVE_PATH = "../results/unet_origin_Results"
IMAGE_SUFFIX = "jpg"
LABEL_SUFFIX = "png"  # 建议标签使用PNG格式
RESULTS_SAVE_PATH = "test_results/original_unet"
NAME_CLASSES = ["background", "brain tumor"]


def compute_hd95(pred, target, class_id=1):
    pred_mask = (pred == class_id).astype(np.uint8)
    target_mask = (target == class_id).astype(np.uint8)

    if np.sum(pred_mask) == 0 or np.sum(target_mask) == 0:
        return np.nan

    distance_pred = distance_transform_edt(1 - pred_mask)
    distance_target = distance_transform_edt(1 - target_mask)

    surf_dist_pred = distance_pred[target_mask == 1]
    surf_dist_target = distance_target[pred_mask == 1]

    surf_dist = np.concatenate([surf_dist_pred, surf_dist_target])
    hd95 = np.percentile(surf_dist, 95)
    return hd95


def val_main(test_dir=osp.join(DATASET_PATH, "Test_Images"),
             result_dir=LABELS_SAVE_PATH,
             gt_dir=osp.join(DATASET_PATH, "Test_Labels"),
             model_path=MODEL_PATH,
             image_suffix=IMAGE_SUFFIX,
             label_suffix=LABEL_SUFFIX,
             result_save_path=RESULTS_SAVE_PATH,
             name_classes=NAME_CLASSES):
    num_classes = len(name_classes)
    image_ids = [x.split(".")[0] for x in os.listdir(test_dir)]

    if not os.path.exists(result_dir):
        os.makedirs(result_dir)

    # 加载模型
    unet = Unet_Origin_Inference(model_path=model_path)
    print(f"\n模型加载完毕：{model_path}")
    print(unet.net)

    # 推理并保存预测结果
    print("\n开始推理测试集...")
    for image_id in tqdm(image_ids):
        image_path = osp.join(test_dir, f"{image_id}.{image_suffix}")
        image = Image.open(image_path)
        pred_mask = unet.get_miou_png(image)  # 确保输出为二值图（0/1或0/255）
        pred_mask.save(osp.join(result_dir, f"{image_id}.{label_suffix}"))

    # 计算指标
    print("\n计算验证指标...")
    hist, IoUs, PA, Recall, Precision, mean_hd95 = compute_mIoU(
        gt_dir, result_dir, image_ids, num_classes, name_classes, image_suffix, label_suffix
    )

    # 保存结果
    show_results(
        result_save_path, hist, IoUs, PA, Recall, Precision,
        name_classes, mean_hd95, class_names=name_classes
    )


if __name__ == "__main__":
    val_main()