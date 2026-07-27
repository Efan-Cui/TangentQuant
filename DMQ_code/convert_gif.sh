#!/bin/bash

# --- 参数配置 ---
INPUT_DIR="/home/cuiyifan/data_hw/Exp_data/ViDIT-Q/logs/w4a8_timestep_aware_cb/generated_videos_opensora"   # 存储 mp4 的源文件夹
OUTPUT_DIR="/home/cuiyifan/data_hw/Exp_data/git"  # 存储 gif 的目标文件夹

# 检查输入文件夹是否存在
if [ ! -d "$INPUT_DIR" ]; then
    echo "错误: 输入文件夹 '$INPUT_DIR' 不存在。"
    exit 1
fi

# 如果输出文件夹不存在则创建
mkdir -p "$OUTPUT_DIR"

# 遍历输入目录下的所有 .mp4 文件
for file in "$INPUT_DIR"/*.mp4; do
    # 检查是否有匹配的文件（防止目录为空时 loop 运行一次）
    if [ -f "$file" ]; then
        # 获取文件名（不带路径和扩展名）
        basename=$(basename "$file")
        filename="${basename%.*}"
        
        # 定义输出路径
        palette_path="${OUTPUT_DIR}/${filename}_palette.png"
        gif_path="${OUTPUT_DIR}/${filename}.gif"

        echo "正在处理: $basename ..."

        # 1. 生成调色板
        ffmpeg -y -i "$file" -vf "fps=10,scale=320:-1:flags=lanczos,palettegen" "$palette_path" -loglevel error

        # 2. 使用调色板生成优化的 GIF
        ffmpeg -y -i "$file" -i "$palette_path" -filter_complex "fps=10,scale=320:-1:flags=lanczos[x];[x][1:v]paletteuse" "$gif_path" -loglevel error

        # 3. 删除临时调色板文件
        rm "$palette_path"

        echo "转换完成: $gif_path"
    else
        echo "在 '$INPUT_DIR' 中未找到 .mp4 文件"
    fi
done

echo "--- 所有任务已完成 ---"