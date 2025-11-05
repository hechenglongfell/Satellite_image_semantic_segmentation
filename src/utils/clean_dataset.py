import os
import glob
import argparse
from tqdm import tqdm
import sys


def process_dataset(data_dir, dry_run=True):
    """
    处理数据集目录：
    1. 遍历images文件夹中的每个图像。
    2. 查找masks文件夹中对应的 '图像名_mask.png/tif' 文件。
    3. 如果找到，则计划重命名该mask文件（去掉_mask后缀）。
    4. 如果找不到，则计划删除该图像文件。

    Args:
        data_dir (str): 数据集目录路径 (e.g., 'data/train')。
        dry_run (bool): 是否为试运行模式。
    """
    print("-" * 60)
    print(f"开始处理目录: {data_dir}")

    image_dir = os.path.join(data_dir, "images")
    mask_dir = os.path.join(data_dir, "masks")
    supported_extensions = ["*.tif", "*.png", "*.jpg", "*.jpeg"]

    if not os.path.isdir(image_dir) or not os.path.isdir(mask_dir):
        print(f"错误: 在 '{data_dir}' 中找不到 'images' 或 'masks' 文件夹，已跳过。")
        return

    # 获取所有图像文件的完整路径
    all_image_files = []
    for ext in supported_extensions:
        all_image_files.extend(glob.glob(os.path.join(image_dir, "**", ext), recursive=True))

    if not all_image_files:
        print("在 images 文件夹中没有找到任何图像文件。")
        return

    # 计划要执行的操作列表
    actions_to_rename = []
    actions_to_delete = []

    print("正在检查图像与掩码的匹配情况...")
    for img_path in tqdm(all_image_files, desc="Scanning images"):
        base_name, img_ext = os.path.splitext(os.path.basename(img_path))

        # 构建预期的带 "_mask" 后缀的掩码文件名
        expected_mask_base = f"{base_name}_mask"

        found_mask_path = None
        # 在masks目录中查找对应的mask文件（支持不同扩展名）
        for mask_ext in [".png", ".tif", ".jpg", ".jpeg"]:
            potential_mask_path = os.path.join(mask_dir, expected_mask_base + mask_ext)
            if os.path.exists(potential_mask_path):
                found_mask_path = potential_mask_path
                break

        if found_mask_path:
            # 如果找到了，计划重命名
            # 新的文件名将是原始图像名加上mask的扩展名
            new_mask_path = os.path.join(mask_dir, base_name + os.path.splitext(found_mask_path)[1])
            actions_to_rename.append((found_mask_path, new_mask_path))
        else:
            # 如果没找到，计划删除图像
            actions_to_delete.append(img_path)

    # --- 报告并执行操作 ---
    if dry_run:
        print("\n[试运行模式] 以下操作将会被执行：")
        if actions_to_rename:
            print(f"\n--- {len(actions_to_rename)} 个掩码文件将被重命名 ---")
            for old, new in actions_to_rename[:10]:  # 只显示前10个作为示例
                print(f"  - 从: {os.path.basename(old)}\n    至: {os.path.basename(new)}")
            if len(actions_to_rename) > 10:
                print("    ...")

        if actions_to_delete:
            print(f"\n--- {len(actions_to_delete)} 个图像文件将被删除 (因找不到对应掩码) ---")
            for path in actions_to_delete[:10]:  # 只显示前10个作为示例
                print(f"  - {path}")
            if len(actions_to_delete) > 10:
                print("    ...")

        if not actions_to_rename and not actions_to_delete:
            print("\n所有文件已是最新状态，无需任何操作。")

    else:  # 执行模式
        print("\n[执行模式] 开始执行文件操作...")
        if actions_to_rename:
            for old, new in tqdm(actions_to_rename, desc="Renaming masks"):
                try:
                    os.rename(old, new)
                except OSError as e:
                    print(f"\n重命名失败: {e}")
            print(f"成功重命名 {len(actions_to_rename)} 个掩码文件。")

        if actions_to_delete:
            for path in tqdm(actions_to_delete, desc="Deleting images"):
                try:
                    os.remove(path)
                except OSError as e:
                    print(f"\n删除失败: {e}")
            print(f"成功删除 {len(actions_to_delete)} 个不匹配的图像文件。")


def main():
    """
    主函数，解析命令行参数并调用处理函数。
    """
    parser = argparse.ArgumentParser(
        description="清理并重命名数据集文件。\n"
        "1. 将 'masks' 文件夹中 'xxx_mask.png' 重命名为 'xxx.png'。\n"
        "2. 删除 'images' 文件夹中找不到对应 'xxx_mask' 文件的图像。",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="执行真正的重命名和删除操作。\n"
        "如果未提供此参数，脚本将以“试运行”模式运行，\n"
        "只列出将要执行的操作，不修改任何文件。",
    )
    args = parser.parse_args()

    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        src_root = os.path.dirname(script_dir)
        project_root = os.path.dirname(src_root)
    except NameError:
        project_root = os.getcwd()

    train_dir = os.path.join(project_root, "data", "train")
    val_dir = os.path.join(project_root, "data", "val")

    is_dry_run = not args.execute

    if is_dry_run:
        print("\n*** 当前为试运行模式，不会修改任何文件。***")
        print("要执行操作，请使用 'python src/utils/clean_dataset.py --execute' 命令。\n")
    else:
        print("\n*** 警告：当前为执行模式，文件将被重命名或永久删除！***\n")

    process_dataset(train_dir, dry_run=is_dry_run)
    process_dataset(val_dir, dry_run=is_dry_run)

    print("-" * 60)
    print("脚本执行完毕。")


if __name__ == "__main__":
    main()
