#!/bin/bash
# 运行电影海报下载脚本

# 确保脚本拥有执行权限
chmod +x download_movies.py

# 设置默认参数
JSON_FILE="../data/inspired/all_movies.json"
OUTPUT_DIR="./movie_posters"
SLEEP_TIME=3
RETRY_COUNT=3

# 打印帮助信息函数
print_help() {
    echo "电影海报下载工具"
    echo "用法: $0 [选项]"
    echo "选项:"
    echo "  -j, --json FILE      指定JSON文件路径 (默认: $JSON_FILE)"
    echo "  -o, --output DIR     指定输出目录 (默认: $OUTPUT_DIR)"
    echo "  -s, --sleep TIME     请求间隔时间(秒) (默认: $SLEEP_TIME)"
    echo "  -r, --retry COUNT    下载失败重试次数 (默认: $RETRY_COUNT)"
    echo "  -c, --continue       断点续传，跳过已下载的电影"
    echo "  -l, --limit COUNT    限制下载数量"
    echo "  -h, --help           显示帮助信息"
    echo ""
    echo "示例:"
    echo "  $0 -j movies.json -o posters -s 2 -r 5 -c  # 从movies.json中下载电影海报到posters目录，间隔2秒，最多重试5次，断点续传"
    exit 0
}

# 解析命令行参数
CONTINUE=""
LIMIT=""

while [[ $# -gt 0 ]]; do
    case $1 in
        -j|--json)
            JSON_FILE="$2"
            shift 2
            ;;
        -o|--output)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        -s|--sleep)
            SLEEP_TIME="$2"
            shift 2
            ;;
        -r|--retry)
            RETRY_COUNT="$2"
            shift 2
            ;;
        -c|--continue)
            CONTINUE="--resume"
            shift
            ;;
        -l|--limit)
            LIMIT="--limit $2"
            shift 2
            ;;
        -h|--help)
            print_help
            ;;
        *)
            echo "未知选项: $1"
            print_help
            ;;
    esac
done

# 检查文件是否存在
if [ ! -f "$JSON_FILE" ]; then
    # 尝试在不同位置查找
    if [ -f "../$JSON_FILE" ]; then
        JSON_FILE="../$JSON_FILE"
    elif [ -f "$(dirname "$0")/../$JSON_FILE" ]; then
        JSON_FILE="$(dirname "$0")/../$JSON_FILE"
    else
        echo "错误: 找不到电影列表文件 '$JSON_FILE'"
        exit 1
    fi
fi

echo "开始下载电影海报..."
echo "电影列表文件: $JSON_FILE"
echo "输出目录: $OUTPUT_DIR"
echo "请求间隔: $SLEEP_TIME 秒"
echo "重试次数: $RETRY_COUNT"
if [ -n "$CONTINUE" ]; then
    echo "断点续传: 是"
fi
if [ -n "$LIMIT" ]; then
    echo "下载限制: $(echo $LIMIT | cut -d' ' -f2)"
fi

# 运行Python脚本
./download_movies.py --json "$JSON_FILE" --output "$OUTPUT_DIR" --sleep "$SLEEP_TIME" --retry "$RETRY_COUNT" $CONTINUE $LIMIT

# 检查运行结果
if [ $? -eq 0 ]; then
    echo "下载完成!"
else
    echo "下载过程中发生错误，请查看日志文件 movie_download.log"
fi 