export HF_ENDPOINT=https://hf-mirror.com
#cd $YOUR_PATH/diffuser-dev/clean_eval/Vbench # Location of evaluate.py file
#export VBENCH_CACHE_DIR="/share/public/video_quant/vm_ckpt/" # Local download directory

current_time=$(date +"%Y%m%d%H%M%S")
JSON="./vbench/VBench_full_info.json"  #JSON：VBench 的 full info json 路径
VIDEO_PATH="/root/user-data/cyf_data/Exp_data/ViDIT-Q/logs_100steps/fp16_inference/processed_videos" # VIDEO_PATH：你上一步整理后的 processed_videos 目录
OUTPUT="/root/user-data/cyf_data/Exp_data/evaluation_results/fp16_steps100/fp16_${current_time}" # OUTPUT：评估结果输出目录
METHOD_TAG="${METHOD_TAG:-$(basename "$(dirname "$(dirname "$(dirname "$VIDEO_PATH")")")")}"
PRECISION_TAG_RAW="${PRECISION_TAG:-$(basename "$(dirname "$VIDEO_PATH")")}"
PRECISION_TAG="${PRECISION_TAG_RAW%_inference}"
mkdir -p "$OUTPUT"
LOG_FILE="$OUTPUT/run.log"
exec > >(tee -a "$LOG_FILE") 2>&1
set -x
echo "Logging to $LOG_FILE"
echo "Method=$METHOD"
echo "Bit-width=$PRECISION_TAG"

# If torch.hub.load reports an error, try using local download by setting --load_ckpt_from_local to True
python evaluate.py --output_path $OUTPUT --full_json_dir $JSON --dimension "aesthetic_quality" --videos_path "$VIDEO_PATH/overall_consistency"
python evaluate.py --output_path $OUTPUT --full_json_dir $JSON --dimension 'scene' --videos_path "$VIDEO_PATH/scene"
python evaluate.py --output_path $OUTPUT --full_json_dir $JSON --dimension "imaging_quality" --videos_path "$VIDEO_PATH/overall_consistency"
python evaluate.py --output_path $OUTPUT --full_json_dir $JSON --dimension "overall_consistency" --videos_path "$VIDEO_PATH/overall_consistency"
python evaluate.py --output_path $OUTPUT --full_json_dir $JSON --dimension 'background_consistency' --videos_path "$VIDEO_PATH/scene"
python evaluate.py --output_path $OUTPUT --full_json_dir $JSON --dimension 'subject_consistency' --videos_path "$VIDEO_PATH/subject_consistency" --load_ckpt_from_local True
python evaluate.py --output_path $OUTPUT --full_json_dir $JSON --dimension 'dynamic_degree' --videos_path "$VIDEO_PATH/subject_consistency"
python evaluate.py --output_path $OUTPUT --full_json_dir $JSON --dimension 'motion_smoothness' --videos_path "$VIDEO_PATH/subject_consistency"

#python evaluate.py --output_path $OUTPUT --full_json_dir $JSON --dimension 'human_action' --videos_path "$VIDEO_PATH/human_action"
#python evaluate.py --output_path $OUTPUT --full_json_dir $JSON --dimension 'temporal_flickering' --videos_path "$VIDEO_PATH/temporal_flickering"
#python evaluate.py --output_path $OUTPUT --full_json_dir $JSON --dimension 'multiple_objects' --videos_path "$VIDEO_PATH/multiple_objects"
#python evaluate.py --output_path $OUTPUT --full_json_dir $JSON --dimension 'subject_consistency' --videos_path "$VIDEO_PATH/subject_consistency"
#python evaluate.py --output_path $OUTPUT --full_json_dir $JSON --dimension 'object_class' --videos_path "$VIDEO_PATH/object_class"
#python evaluate.py --output_path $OUTPUT --full_json_dir $JSON --dimension 'color' --videos_path "$VIDEO_PATH/color"
#python evaluate.py --output_path $OUTPUT --full_json_dir $JSON --dimension 'appearance_style' --videos_path "$VIDEO_PATH/appearance_style"
#python evaluate.py --output_path $OUTPUT --full_json_dir $JSON --dimension 'temporal_style' --videos_path "$VIDEO_PATH/temporal_style"
#python evaluate.py --output_path $OUTPUT --full_json_dir $JSON --dimension 'spatial_relationship' --videos_path "$VIDEO_PATH/spatial_relationship"

python summarize_results.py --output_path "$OUTPUT" --method_tag "$METHOD_TAG" --precision_tag "$PRECISION_TAG"
