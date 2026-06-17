"""
局部缺陷定位评估工具 - 通用版本

可用于任何支持以下接口的图像质量/缺陷检测模型:
- infer(image: PIL.Image, return_map: bool) -> (score: float, qmap: np.ndarray | None)

使用方法:
```python
from test_local_defect_eval import LocalDefectEvaluator, ImageProvider

# 方式1: 使用内置的 EUVP 数据集图像收集器
evaluator = LocalDefectEvaluator(model=your_model)
metrics = evaluator.evaluate(
    image_paths=euvp_good_images,  # 或使用 collect_good_images_from_euvp()
    num_samples=80,
)

# 方式2: 自定义图像推理函数
def my_infer_fn(image, return_map):
    score = model(image)
    qmap = model.get_qmap(image) if return_map else None
    return score, qmap

evaluator = LocalDefectEvaluator(inference_fn=my_infer_fn)
metrics = evaluator.evaluate(image_paths=["path/to/image.png"], ...)
```
"""

import os
import random
from pathlib import Path
from typing import Any, Callable, Protocol, TypeVar, Union

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

import torch

# 类型定义
NDArray = np.ndarray
ImagePaths = list[str]
T = TypeVar("T", bound="IQAInferenceInterface")


class IQAInferenceInterface(Protocol):
    """图像质量模型推理接口
    
    任何实现此接口的模型都可以用于评估。
    """

    def infer(
        self,
        image: Image.Image,
        return_map: bool = False,
    ) -> tuple[float, NDArray | None]:
        """
        推理单张图像

        Args:
            image: PIL Image 对象
            return_map: 是否返回质量图

        Returns:
            (score, qmap): 
                - score: 图像质量分数 (float)
                - qmap: 质量图, shape (H, W) 或 (C, H, W), 如不需要则返回 None
        """
        ...


def add_local_defect(
    img: NDArray,
    min_ratio: float = 0.2,
    max_ratio: float = 0.4,
    mode: str = "blur",
) -> tuple[NDArray, NDArray]:
    """
    在图像上合成一个局部缺陷，并返回缺陷图像与 GT 掩码。

    Args:
        img: H x W x 3, uint8, RGB
        min_ratio: 缺陷最小比例
        max_ratio: 缺陷最大比例
        mode: 缺陷类型 ("blur", "noise", "block")

    Returns:
        defect_img: H x W x 3, uint8
        mask: H x W, float32, 0/1 (1 表示缺陷区域)
    """
    h, w, _ = img.shape

    # 随机矩形大小
    rh = random.uniform(min_ratio, max_ratio)
    rw = random.uniform(min_ratio, max_ratio)
    rect_h = max(4, int(h * rh))
    rect_w = max(4, int(w * rw))

    # 随机位置（保证矩形在图内）
    top = random.randint(0, max(0, h - rect_h))
    left = random.randint(0, max(0, w - rect_w))
    bottom = top + rect_h
    right = left + rect_w

    defect_img = img.copy()
    mask = np.zeros((h, w), dtype=np.float32)
    mask[top:bottom, left:right] = 1.0

    roi = defect_img[top:bottom, left:right]

    if mode == "blur":
        # 高斯模糊
        k = max(3, int(min(rect_h, rect_w) // 5) * 2 + 1)
        roi_def = cv2.GaussianBlur(roi, (k, k), 0)
    elif mode == "noise":
        # 高斯噪声
        noise = np.random.normal(0, 25, roi.shape).astype(np.float32)
        roi_def = np.clip(roi.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    elif mode == "block":
        # 打黑块
        roi_def = np.zeros_like(roi)
    else:
        raise ValueError(f"Unknown defect mode: {mode}")

    defect_img[top:bottom, left:right] = roi_def
    return defect_img, mask


def normalize_map(x: NDArray) -> NDArray:
    """归一化质量图为 [0, 1] 范围"""
    x = x.astype(np.float32)
    mn, mx = float(x.min()), float(x.max())
    if mx - mn < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return (x - mn) / (mx - mn)


def collect_good_images_from_euvp(root: str | None = None) -> ImagePaths:
    """
    从 EUVP 数据集收集"好"图像用于评估

    Args:
        root: 数据集根目录，默认使用标准路径

    Returns:
        图像路径列表
    """
    if root is None:
        root = os.getenv("DAGF_EUVP_GOOD_DIR")
    if root is None:
        raise ValueError("Pass root=... or set DAGF_EUVP_GOOD_DIR.")

    if not os.path.exists(root):
        return []

    exts = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.PNG")
    paths: ImagePaths = []
    for ext in exts:
        paths.extend(str(p) for p in Path(root).glob(ext))
    return sorted(paths)


def collect_images_from_dir(
    root: str,
    extensions: tuple[str, ...] = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.PNG"),
    recursive: bool = True,
) -> ImagePaths:
    """
    从指定目录收集图像

    Args:
        root: 图像目录
        extensions: 接受的图像扩展名
        recursive: 是否递归搜索子目录

    Returns:
        图像路径列表
    """
    if not os.path.exists(root):
        return []

    paths: ImagePaths = []
    root_path = Path(root)

    if recursive:
        for ext in extensions:
            paths.extend(str(p) for p in root_path.rglob(ext))
    else:
        for ext in extensions:
            paths.extend(str(p) for p in root_path.glob(ext))

    return sorted(paths)


class LocalDefectEvaluator:
    """
    局部缺陷定位评估器

    支持任意实现推理接口的模型，包括:
    - 直接传入模型对象 (需有 infer 方法)
    - 传入自定义推理函数
    """

    def __init__(
        self,
        model: IQAInferenceInterface | None = None,
        inference_fn: Callable[[Image.Image, bool], tuple[float, NDArray | None]] | None = None,
        image_size: int = 336,
        device: str = "auto",
        seed: int = 42,
    ):
        """
        初始化评估器

        Args:
            model: 实现了 infer 方法的模型对象
            inference_fn: 自定义推理函数, 签名为 (image, return_map) -> (score, qmap)
            image_size: 可视化用的图像尺寸
            device: 设备 ("cpu", "cuda", "auto")
            seed: 随机种子
        """
        if model is None and inference_fn is None:
            raise ValueError("必须提供 model 或 inference_fn 之一")

        self._model = model
        self._inference_fn = inference_fn
        self.image_size = image_size
        self.device = device
        self.seed = seed

    @property
    def _infer(self) -> Callable[[Image.Image, bool], tuple[float, NDArray | None]]:
        """获取推理函数"""
        if self._inference_fn is not None:
            return self._inference_fn
        assert self._model is not None
        return self._model.infer

    def _set_random_seed(self, seed: int) -> None:
        """设置随机种子保证可复现性"""
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def evaluate(
        self,
        image_paths: ImagePaths,
        num_samples: int = 50,
        defect_mode: str = "blur",
        output_dir: str = "visualizations_local_defect",
        seed: int | None = None,
        return_metrics: bool = True,
        save_visualizations: bool = True,
    ) -> dict[str, Any]:
        """
        运行局部缺陷定位评估

        Args:
            image_paths: 输入图像路径列表
            num_samples: 采样数量
            defect_mode: 缺陷类型 ("blur", "noise", "block")
            output_dir: 可视化输出目录
            seed: 随机种子, 默认使用初始化时的种子
            return_metrics: 是否返回指标字典
            save_visualizations: 是否保存可视化图像

        Returns:
            包含各项评估指标的字典
        """
        use_seed = seed if seed is not None else self.seed
        self._set_random_seed(use_seed)

        os.makedirs(output_dir, exist_ok=True)

        vis_size = self.image_size

        # 采样
        if len(image_paths) > num_samples:
            image_paths = random.sample(image_paths, num_samples)

        score_deltas = []
        original_scores = []
        defect_scores = []
        normalized_drops = []

        pixel_aucs = []
        energy_hit_ratios = []

        num_vis = min(10, len(image_paths))
        vis_count = 0

        for idx, img_path in enumerate(image_paths):
            try:
                img = Image.open(img_path).convert("RGB")
            except Exception:
                continue

            img_resized = img.resize((vis_size, vis_size), Image.BILINEAR)
            img_np = np.array(img_resized)  # H x W x 3, RGB

            # 合成缺陷
            defect_img_np, mask = add_local_defect(img_np, mode=defect_mode)
            defect_pil = Image.fromarray(defect_img_np)

            # 推理
            score_orig = self._infer(img_resized, return_map=False)
            if isinstance(score_orig, tuple):
                score_orig = score_orig[0]
            score_defect, qmap_defect = self._infer(defect_pil, return_map=True)

            score_orig = float(score_orig)
            score_defect = float(score_defect)
            score_delta = score_orig - score_defect
            ndr = score_delta / (abs(score_orig) + 1e-5)

            original_scores.append(score_orig)
            defect_scores.append(score_defect)
            score_deltas.append(score_delta)
            normalized_drops.append(ndr)

            defect_prob_up_norm = None
            if qmap_defect is not None:
                qmap_scalar = self._process_qmap(qmap_defect)

                if qmap_scalar is not None:
                    # 按"质量图"语义转成缺陷概率图：越大越像缺陷
                    q_norm = normalize_map(qmap_scalar)
                    defect_prob = 1.0 - q_norm

                    # GT mask 对齐到 qmap 尺寸
                    hq, wq = defect_prob.shape
                    mask_small = cv2.resize(mask, (wq, hq), interpolation=cv2.INTER_NEAREST)

                    gt_flat = (mask_small.flatten() >= 0.5).astype(np.uint8)
                    pred_flat = defect_prob.flatten().astype(np.float32)

                    # Pixel-wise AUC
                    if gt_flat.min() != gt_flat.max():
                        try:
                            auc = float(roc_auc_score(gt_flat, pred_flat))
                            pixel_aucs.append(auc)
                        except ValueError:
                            pass

                    # Energy hit ratio
                    defect_prob_pos = defect_prob - defect_prob.min()
                    total_energy = float(defect_prob_pos.sum())
                    if total_energy > 1e-8:
                        hit_energy = float((defect_prob_pos * mask_small).sum())
                        energy_hit_ratios.append(hit_energy / total_energy)

                    defect_prob_up = cv2.resize(
                        defect_prob, (vis_size, vis_size), interpolation=cv2.INTER_LINEAR
                    )
                    defect_prob_up_norm = normalize_map(defect_prob_up)

            # 保存可视化
            if save_visualizations and vis_count < num_vis:
                vis_count += 1
                self._save_visualization(
                    img_np=img_np,
                    defect_img_np=defect_img_np,
                    mask=mask,
                    defect_prob_up_norm=defect_prob_up_norm,
                    score_orig=score_orig,
                    score_defect=score_defect,
                    score_delta=score_delta,
                    ndr=ndr,
                    output_dir=output_dir,
                    idx=idx,
                    vis_size=vis_size,
                )

        if not score_deltas:
            print("No valid score pairs collected. Please check model and data paths.")
            return {} if return_metrics else None

        return self._compute_metrics(
            original_scores=original_scores,
            defect_scores=defect_scores,
            score_deltas=score_deltas,
            normalized_drops=normalized_drops,
            pixel_aucs=pixel_aucs,
            energy_hit_ratios=energy_hit_ratios,
            seed=use_seed,
            output_dir=output_dir,
            return_metrics=return_metrics,
        )

    def _process_qmap(self, qmap: Any) -> NDArray | None:
        """处理不同格式的质量图"""
        if isinstance(qmap, torch.Tensor):
            qmap_tensor = qmap.detach().cpu()
            if qmap_tensor.ndim == 4:
                qmap_tensor = qmap_tensor[0]
            if qmap_tensor.ndim == 3:
                qmap_scalar = qmap_tensor.mean(dim=0).numpy()
            elif qmap_tensor.ndim == 2:
                qmap_scalar = qmap_tensor.numpy()
            else:
                qmap_scalar = None
        else:
            qmap_np = np.asarray(qmap)
            if qmap_np.ndim == 3:
                qmap_scalar = qmap_np.mean(axis=0)
            elif qmap_np.ndim == 2:
                qmap_scalar = qmap_np
            else:
                qmap_scalar = None
        return qmap_scalar

    def _save_visualization(
        self,
        img_np: NDArray,
        defect_img_np: NDArray,
        mask: NDArray,
        defect_prob_up_norm: NDArray | None,
        score_orig: float,
        score_defect: float,
        score_delta: float,
        ndr: float,
        output_dir: str,
        idx: int,
        vis_size: int,
    ) -> None:
        """保存单个样本的可视化结果"""
        # GT mask 可视化
        mask_up = cv2.resize(mask, (vis_size, vis_size), interpolation=cv2.INTER_NEAREST)
        mask_color = np.zeros_like(defect_img_np)
        mask_color[mask_up > 0.5] = [255, 0, 0]  # 红色缺陷区域

        # 第四张图：优先显示缺陷热力图；若无 qmap 则显示文本面板
        if defect_prob_up_norm is not None:
            defect_prob_color = cv2.applyColorMap(
                np.uint8(defect_prob_up_norm * 255), cv2.COLORMAP_JET
            )
            info_img = cv2.cvtColor(defect_prob_color, cv2.COLOR_BGR2RGB)
        else:
            info_img = np.full_like(defect_img_np, 30)

        text_color_main = (255, 255, 255)
        text_color_delta = (0, 255, 255)

        for i, (text, y_pos) in enumerate(
            [
                (f"orig: {score_orig:.4f}", int(vis_size * 0.35)),
                (f"def:  {score_defect:.4f}", int(vis_size * 0.50)),
                (f"delta:{score_delta:.4f}", int(vis_size * 0.65)),
                (f"ndr:  {ndr * 100:.2f}%", int(vis_size * 0.80)),
            ]
        ):
            cv2.putText(
                info_img,
                text,
                (20, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                text_color_delta if i >= 2 else text_color_main,
                2,
                cv2.LINE_AA,
            )

        # 拼接：原图 / 缺陷图 / GT mask / 分数变化信息
        row1 = np.hstack([img_np, defect_img_np])
        row2 = np.hstack([mask_color, info_img])
        vis_img = np.vstack([row1, row2])

        save_name = f"sample_{idx:04d}.png"
        Image.fromarray(vis_img).save(os.path.join(output_dir, save_name))

    def _compute_metrics(
        self,
        original_scores: list[float],
        defect_scores: list[float],
        score_deltas: list[float],
        normalized_drops: list[float],
        pixel_aucs: list[float],
        energy_hit_ratios: list[float],
        seed: int,
        output_dir: str,
        return_metrics: bool,
    ) -> dict[str, Any] | None:
        """计算并打印评估指标"""
        orig_arr = np.array(original_scores, dtype=np.float32)
        defect_arr = np.array(defect_scores, dtype=np.float32)
        delta_arr = np.array(score_deltas, dtype=np.float32)

        mean_orig = float(orig_arr.mean())
        mean_defect = float(defect_arr.mean())
        mean_delta = float(delta_arr.mean())
        std_delta = float(delta_arr.std())
        drop_ratio = float((delta_arr > 0).mean())
        ndr_arr = np.array(normalized_drops, dtype=np.float32)
        mean_ndr = float(ndr_arr.mean()) if len(ndr_arr) > 0 else float("nan")
        std_ndr = float(ndr_arr.std()) if len(ndr_arr) > 0 else float("nan")

        # Cohen's d
        delta_std_for_d = float(delta_arr.std(ddof=1)) if len(delta_arr) > 1 else 0.0
        cohens_d = float(mean_delta / delta_std_for_d) if delta_std_for_d > 1e-8 else float("nan")

        print("==== Local Defect Sensitivity & Localization Evaluation ====")
        print(f"Num images: {len(score_deltas)}")
        print(f"Fixed seed: {seed}")
        print(f"Mean original score: {mean_orig:.4f}")
        print(f"Mean defect score:   {mean_defect:.4f}")
        print(f"Mean score delta (orig - defect): {mean_delta:.4f}")
        print(f"Std score delta: {std_delta:.4f}")
        print(f"Drop ratio (delta > 0): {drop_ratio * 100:.2f}%")
        print(f"Mean NDR: {mean_ndr * 100:.2f}%")
        print(f"Std NDR: {std_ndr * 100:.2f}%")
        print(f"Cohen's d (paired deltas): {cohens_d:.4f}")

        if pixel_aucs:
            print(f"Pixel-wise ROC-AUC: {np.mean(pixel_aucs):.4f}")
        else:
            print("Pixel-wise ROC-AUC: N/A (no valid qmap or invalid GT classes)")

        if energy_hit_ratios:
            print(f"Energy Hit Ratio: {np.mean(energy_hit_ratios) * 100:.2f}%")
        else:
            print("Energy Hit Ratio: N/A (no valid qmap energy)")

        print(f"Visualizations saved to: {output_dir}")

        metrics = {
            "num_images": len(score_deltas),
            "seed": seed,
            "mean_original_score": mean_orig,
            "mean_defect_score": mean_defect,
            "mean_score_delta": mean_delta,
            "std_score_delta": std_delta,
            "drop_ratio": drop_ratio,
            "mean_ndr": mean_ndr,
            "std_ndr": std_ndr,
            "cohens_d": cohens_d,
            "pixel_auc": float(np.mean(pixel_aucs)) if pixel_aucs else float("nan"),
            "energy_hit_ratio": float(np.mean(energy_hit_ratios)) if energy_hit_ratios else float("nan"),
            "output_dir": output_dir,
        }

        if return_metrics:
            return metrics
        return None


# ============== 便捷函数 ==============

def create_evaluator_from_model(
    model: IQAInferenceInterface,
    image_size: int = 336,
    seed: int = 42,
) -> LocalDefectEvaluator:
    """
    从模型对象创建评估器

    Args:
        model: 实现了 infer 方法的模型对象
        image_size: 图像尺寸
        seed: 随机种子

    Returns:
        LocalDefectEvaluator 实例
    """
    return LocalDefectEvaluator(model=model, image_size=image_size, seed=seed)


def create_evaluator_from_fn(
    inference_fn: Callable[[Image.Image, bool], tuple[float, NDArray | None]],
    image_size: int = 336,
    seed: int = 42,
) -> LocalDefectEvaluator:
    """
    从自定义推理函数创建评估器

    Args:
        inference_fn: 推理函数, 签名为 (image, return_map) -> (score, qmap)
        image_size: 图像尺寸
        seed: 随机种子

    Returns:
        LocalDefectEvaluator 实例
    """
    return LocalDefectEvaluator(inference_fn=inference_fn, image_size=image_size, seed=seed)


def run_evaluation(
    model: IQAInferenceInterface | None = None,
    inference_fn: Callable[[Image.Image, bool], tuple[float, NDArray | None]] | None = None,
    image_paths: ImagePaths | None = None,
    data_dir: str | None = None,
    num_samples: int = 50,
    defect_mode: str = "blur",
    output_dir: str = "visualizations_local_defect",
    seed: int = 42,
) -> dict[str, Any]:
    """
    一键运行评估的便捷函数

    Args:
        model: 模型对象 (与 inference_fn 二选一)
        inference_fn: 自定义推理函数
        image_paths: 图像路径列表 (与 data_dir 二选一)
        data_dir: 图像目录, 会自动收集该目录下所有图像
        num_samples: 采样数量
        defect_mode: 缺陷类型
        output_dir: 输出目录
        seed: 随机种子

    Returns:
        评估指标字典
    """
    # 收集图像
    if image_paths is None:
        if data_dir is not None:
            image_paths = collect_images_from_dir(data_dir)
        else:
            image_paths = collect_good_images_from_euvp()

    if not image_paths:
        print("No images found for evaluation.")
        return {}

    # 创建评估器
    if model is not None:
        evaluator = create_evaluator_from_model(model, seed=seed)
    elif inference_fn is not None:
        evaluator = create_evaluator_from_fn(inference_fn, seed=seed)
    else:
        raise ValueError("必须提供 model 或 inference_fn")

    # 运行评估
    return evaluator.evaluate(
        image_paths=image_paths,
        num_samples=num_samples,
        defect_mode=defect_mode,
        output_dir=output_dir,
    )


# ============== 兼容旧接口 ==============

def evaluate_local_defect_localization(
    model: Any,
    image_paths: ImagePaths,
    num_samples: int = 50,
    defect_mode: str = "blur",
    output_dir: str = "visualizations_local_defect",
    seed: int = 42,
    return_metrics: bool = False,
) -> dict | None:
    """
    兼容旧接口的包装函数

    Args:
        model: IQAModel 实例
        image_paths: 图像路径列表
        num_samples: 采样数量
        defect_mode: 缺陷类型
        output_dir: 输出目录
        seed: 随机种子
        return_metrics: 是否返回指标

    Returns:
        评估指标字典 (如果 return_metrics=True)
    """
    evaluator = LocalDefectEvaluator(model=model, image_size=336, seed=seed)
    return evaluator.evaluate(
        image_paths=image_paths,
        num_samples=num_samples,
        defect_mode=defect_mode,
        output_dir=output_dir,
        return_metrics=return_metrics,
    )
