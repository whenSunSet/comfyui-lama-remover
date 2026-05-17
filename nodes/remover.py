from PIL import ImageOps, ImageFilter
import torch
import numpy as np
from ..utils import cropimage, padimage, padmask, tensor2pil, pil2tensor, cropimage, pil2comfy
from ..lama import model
from torchvision import transforms

class LamaRemover:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "images": ("IMAGE",),
                "masks": ("MASK",),
                "mask_threshold":("INT", {"default": 250, "min": 0, "max": 255, "step": 1, "display": "slider"}),
                "gaussblur_radius": ("INT", {"default": 8, "min": 0, "max": 20, "step": 1, "display": "slider"}),
                "invert_mask": ("BOOLEAN", {"default": False}),
            },
        }
    
    CATEGORY = "LamaRemover"
    RETURN_NAMES = ("images",)
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "lama_remover"

    def lama_remover(self, images, masks, mask_threshold, gaussblur_radius, invert_mask):
        mylama = model.BigLama()
        ten2pil = transforms.ToPILImage()

        results=[]
        
        for image, mask in zip(images, masks):
            ori_image = tensor2pil(image)
            print(f"input image size :{ori_image.size}")

            w, h = ori_image.size
            p_image = padimage(ori_image)
            pt_image = pil2tensor(p_image)

            mask = mask.unsqueeze(0)
            ori_mask = ten2pil(mask)
            ori_mask = ori_mask.convert('L')
            print(f"input mask size :{ori_mask.size}")

            p_mask = padmask(ori_mask)

            if p_mask.size != p_image.size:
                print("resize mask")
                p_mask = p_mask.resize(p_image.size)

            # invert mask
            # 反转遮罩
            if not invert_mask:
                p_mask = ImageOps.invert(p_mask)
            
            # gaussian Blur
            # 高斯模糊遮罩（模糊的是白色）
            p_mask = p_mask.filter(ImageFilter.GaussianBlur(radius=gaussblur_radius))

            # mask_threshold
            # 遮罩阈值，越大越强
            gray = p_mask.point(lambda x: 0 if x>mask_threshold else 255)

            pt_mask = pil2tensor(gray)

            # lama
            # lama模型
            result = mylama(pt_image, pt_mask)

            img_result = ten2pil(result)

            # crop into the original size
            # 裁剪成输入大小
            x, y = img_result.size
            if x > w or y > h:
                img_result = cropimage(img_result, w, h)

            # turn to comfyui tensor
            # 变成comfyui格式（i,h,w,c）
            i = pil2comfy(img_result)
            results.append(i)
       
        return (torch.cat(results, dim=0),)



class LamaRemoverIMG:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "images": ("IMAGE",),
                "masks": ("IMAGE",),
                "mask_threshold":("INT", {"default": 250, "min": 0, "max": 255, "step": 1, "display": "slider"}),
                "gaussblur_radius": ("INT", {"default": 8, "min": 0, "max": 20, "step": 1, "display": "slider"}),
                "invert_mask": ("BOOLEAN", {"default": False}),
            },
        }
    
    CATEGORY = "LamaRemover"
    RETURN_NAMES = ("images",)
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "lama_remover_IMG"

    def lama_remover_IMG(self, images, masks, mask_threshold, gaussblur_radius, invert_mask):
        mylama = model.BigLama()
        ten2pil = transforms.ToPILImage()

        results=[]
        
        for image, mask in zip(images, masks):
            ori_image = tensor2pil(image)
            print(f"input image size :{ori_image.size}")

            w, h = ori_image.size
            p_image = padimage(ori_image)
            pt_image = pil2tensor(p_image)

            mask = mask.movedim(0, -1).movedim(0,-1)
            ori_mask = ten2pil(mask)
            ori_mask = ori_mask.convert('L')
            print(f"input mask size :{ori_mask.size}")

            p_mask = padmask(ori_mask)

            if p_mask.size != p_image.size:
                print("resize mask")
                p_mask = p_mask.resize(p_image.size)

            # invert mask
            # 反转遮罩
            if not invert_mask:
                p_mask = ImageOps.invert(p_mask)

            # gaussian Blur
            # 高斯模糊遮罩（模糊的是黑色所以需要反转操作）
            p_mask = p_mask.filter(ImageFilter.GaussianBlur(radius=gaussblur_radius))

            # mask_threshold
            # 遮罩阈值，越大越强
            gray = p_mask.point(lambda x: 0 if x>mask_threshold else 255)

            pt_mask = pil2tensor(gray)

            # lama
            # lama模型
            result = mylama(pt_image, pt_mask)

            img_result = ten2pil(result)

            # crop into the original size
            # 裁剪成输入大小
            x, y = img_result.size
            if x > w or y > h:
                img_result = cropimage(img_result, w, h)

            # turn to comfyui tensor
            # 变成comfyui格式（i,h,w,c）
            i = pil2comfy(img_result)
            results.append(i)
       
        return (torch.cat(results, dim=0),)


class TemporalSmooth:
    """
    时序高斯平滑节点
    对 LaMa 逐帧修复结果进行时域平滑，消除帧间闪烁
    仅在 mask 区域内执行混合，非 mask 区域保持原始修复结果不变
    """

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "images": ("IMAGE",),  # LaMa 修复后的帧序列 (B, H, W, C)
                "masks":  ("IMAGE",),  # mask 帧序列，白色=字幕区域 (B or 1, H, W, C)
                "window_size": ("INT", {"default": 5, "min": 3, "max": 15, "step": 2, "display": "slider"}),
            },
        }

    CATEGORY = "LamaRemover"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "temporal_smooth"

    def temporal_smooth(self, images, masks, window_size):
        # images: (B, H, W, C) float32 tensor, 0~1
        # masks:  (B or 1, H, W, C) float32 tensor, 0~1，白色=字幕区域
        B, H, W, C = images.shape

        # 转 numpy，便于运算
        frames = images.cpu().numpy().astype(np.float64)  # (B, H, W, C)

        # mask 统一到 B 帧，取灰度，二值化（>0.5 = 要平滑的区域）
        if masks.shape[0] == 1:
            mask_np = masks[0].cpu().numpy().mean(axis=-1)  # (H, W)
            mask_bin = (mask_np > 0.5)                       # (H, W) bool
            mask_list = [mask_bin] * B
        else:
            mask_list = []
            for m in masks:
                m_np = m.cpu().numpy().mean(axis=-1)
                mask_list.append(m_np > 0.5)

        # 构建高斯核权重
        half_k = window_size // 2
        # 用 scipy/numpy 模拟 cv2.getGaussianKernel
        xs = np.arange(window_size, dtype=np.float64) - half_k
        sigma = max(0.5, half_k / 2.5)
        weights = np.exp(-(xs ** 2) / (2 * sigma * sigma))
        weights /= weights.sum()

        result_frames = []
        for i in range(B):
            start = max(0, i - half_k)
            end   = min(B, i + half_k + 1)

            # 截取对应权重并重新归一化
            w_start = start - (i - half_k)
            w_end   = w_start + (end - start)
            local_w = weights[w_start:w_end].copy()
            local_w /= local_w.sum()

            # 高斯加权混合
            blended = np.zeros((H, W, C), dtype=np.float64)
            for j_idx, j in enumerate(range(start, end)):
                blended += frames[j] * local_w[j_idx]

            # 仅替换 mask 区域
            out = frames[i].copy()
            mask_3ch = np.stack([mask_list[i]] * C, axis=-1)  # (H, W, C)
            out[mask_3ch] = np.clip(blended, 0.0, 1.0)[mask_3ch]

            result_frames.append(out)

        # 转回 tensor
        result_np = np.stack(result_frames, axis=0).astype(np.float32)  # (B, H, W, C)
        result_tensor = torch.from_numpy(result_np)
        print(f"[TemporalSmooth] processed {B} frames, window_size={window_size}")
        return (result_tensor,)


class BBoxListToMask:
    """
    多 bbox 合并生成 mask 节点
    输入多个 bbox 坐标（JSON 格式），一次性生成合并后的二值 mask
    支持 bbox 向外扩充，对应文档的 10% 扩充逻辑
    """

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image_width":  ("INT",    {"default": 512, "min": 1, "max": 8192}),
                "image_height": ("INT",    {"default": 512, "min": 1, "max": 8192}),
                "bboxes":       ("STRING", {
                    "default": "[[x, y, w, h]]",
                    "multiline": True,
                }),
                "expand":       ("FLOAT",  {"default": 0.1, "min": 0.0, "max": 1.0, "step": 0.01, "display": "slider"}),
            },
        }

    CATEGORY = "LamaRemover"
    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    FUNCTION = "bbox_list_to_mask"

    def bbox_list_to_mask(self, image_width, image_height, bboxes, expand):
        import json

        W, H = image_width, image_height

        # 解析 bbox 列表，格式：[[x, y, w, h], ...]
        try:
            bbox_list = json.loads(bboxes)
            if not isinstance(bbox_list, list):
                raise ValueError("bboxes 必须是列表")
            # 兼容单个 bbox 不带外层列表：[x,y,w,h]
            if len(bbox_list) > 0 and not isinstance(bbox_list[0], list):
                bbox_list = [bbox_list]
        except Exception as e:
            print(f"[BBoxListToMask] 解析 bboxes 失败: {e}，使用空 mask")
            mask = torch.zeros((1, H, W), dtype=torch.float32)
            return (mask,)

        # 创建黑底 mask
        mask = torch.zeros((H, W), dtype=torch.float32)

        for bbox in bbox_list:
            if len(bbox) != 4:
                print(f"[BBoxListToMask] 跳过无效 bbox: {bbox}（需要 [x, y, w, h]）")
                continue

            x, y, w, h = bbox

            # 向外扩充 expand 比例（对应文档的 10% 扩充）
            x1 = max(0, int(x - w * expand))
            y1 = max(0, int(y - h * expand))
            x2 = min(W, int(x + w + w * expand))
            y2 = min(H, int(y + h + h * expand))

            mask[y1:y2, x1:x2] = 1.0
            print(f"[BBoxListToMask] bbox [{x},{y},{w},{h}] → 扩充后 [{x1},{y1},{x2},{y2}]")

        print(f"[BBoxListToMask] 生成 mask: {W}x{H}，共 {len(bbox_list)} 个 bbox")
        return (mask.unsqueeze(0),)  # (1, H, W)


NODE_CLASS_MAPPINGS = {
    "LamaRemover": LamaRemover,
    "LamaRemoverIMG": LamaRemoverIMG,
    "TemporalSmooth": TemporalSmooth,
    "BBoxListToMask": BBoxListToMask,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LamaRemover": "Big lama Remover",
    "LamaRemoverIMG": "Big lama Remover(IMG)",
    "TemporalSmooth": "Temporal Smooth",
    "BBoxListToMask": "BBox List To Mask",
}