#!/bin/bash

# --- 設定 ---
# 同時に実行する最大のジョブ数。マシンのCPUコア数などに合わせて調整してください。
MAX_JOBS=5

# スクリプトが置かれているディレクトリを基準にプロジェクトルートを設定
SCRIPT_DIR=$(cd $(dirname $0); pwd)
PROJECT_ROOT="/home/sakoda/HDNNP_FORCE_PYTORCH/1001_111Pt1Al101_121Pt1Al101"

# 結果を保存するベースディレクトリ
EXPERIMENTS_BASE_DIR="${PROJECT_ROOT}/experiments_output"


# --- 1つの実験を実行する関数 (変更あり) ---
run_experiment() {
    # 関数に渡された引数を読み込む
    RCUT=$1
    HIDDEN=$2
    ALPHA_E=$3
    BETA_F=$4

    # パラメータに基づいたディレクトリ名を生成
    HIDDEN_NAME=${HIDDEN// /_}
    RCUT_NAME="R${RCUT//./p}"
    ALPHA_E_NAME="A${ALPHA_E//./p}"
    BETA_F_NAME="B${BETA_F//./p}"
    RUN_NAME="${RCUT_NAME}_H${HIDDEN_NAME}_${ALPHA_E_NAME}_${BETA_F_NAME}"
    
    OUTPUT_DIR="${EXPERIMENTS_BASE_DIR}/${RUN_NAME}"

    # 各ジョブのログを個別のファイルにリダイレクト
    LOG_FILE="${OUTPUT_DIR}/${RUN_NAME}.log"
    mkdir -p "${OUTPUT_DIR}"

    # --- 実行ブロック ---
    # { ... } > で囲むことで、このブロック全体の標準出力と標準エラー出力をログファイルに送る
    {
        echo "========================================================================"
        echo "--- Starting Experiment: ${RUN_NAME}"
        echo "--- Output Directory:   ${OUTPUT_DIR}"
        echo "--- Log File:           ${LOG_FILE}"
        echo "--- Parameters:"
        echo "    R_CUT:          ${RCUT}"
        echo "    HIDDEN_LAYERS:  ${HIDDEN}"
        echo "    LOSS_ALPHA_E:   ${ALPHA_E}"
        echo "    LOSS_BETA_F:    ${BETA_F}"
        echo "========================================================================"
        
        # --- ステップ1: 学習の実行 ---
        echo ""
        echo "--- [Step 1/5] Running Training..."
        python "${PROJECT_ROOT}/scripts/run_train.py" \
            --R_CUT ${RCUT} \
            --HIDDEN_LAYERS ${HIDDEN} \
            --LOSS_ALPHA_E ${ALPHA_E} \
            --LOSS_BETA_F ${BETA_F} \
            --CHECKPOINT_DIR "${OUTPUT_DIR}"

        # 学習の終了コードを確認
        train_exit_code=$?
        if [ ${train_exit_code} -ne 0 ]; then
            echo ""
            echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
            echo "!!! Training failed for ${RUN_NAME} with exit code ${train_exit_code}."
            echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
            # 異常終了を示す終了コードを返す
            exit ${train_exit_code}
        fi
        echo "--- Training finished successfully."

        # --- ステップ2: 推論・評価の実行 ---
        echo ""
        echo "--- [Step 2/5] Running Inference..."
        python "${PROJECT_ROOT}/scripts/run_infer.py" \
            --CHECKPOINT_DIR "${OUTPUT_DIR}"
        
        infer_exit_code=$?
        if [ ${infer_exit_code} -ne 0 ]; then
            echo ""
            echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
            echo "!!! Inference failed for ${RUN_NAME} with exit code ${infer_exit_code}."
            echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
            exit ${infer_exit_code}
        fi
        echo "--- Inference finished successfully."
        
        # --- ステップ3: 記述子空間の分析 ---
        echo ""
        echo "--- [Step 3/5] Running Descriptor Analysis..."
        python "${PROJECT_ROOT}/scripts/analyze_descriptors.py" \
            --checkpoint-dir "${OUTPUT_DIR}"
        
        analyze_exit_code=$?
        if [ ${analyze_exit_code} -ne 0 ]; then
            echo ""
            echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
            echo "!!! Descriptor analysis failed for ${RUN_NAME} with exit code ${analyze_exit_code}."
            echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
            exit ${analyze_exit_code}
        fi
        echo "--- Descriptor analysis finished successfully."

        # --- ステップ4: 外れ値原子の特定 ---
        echo ""
        echo "--- [Step 4/5] Running Outlier Diagnosis..."
        python "${PROJECT_ROOT}/scripts/diagnose_outliers.py" \
            --checkpoint-dir "${OUTPUT_DIR}"

        diagnose_exit_code=$?
        if [ ${diagnose_exit_code} -ne 0 ]; then
            echo ""
            echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
            echo "!!! Outlier diagnosis failed for ${RUN_NAME} with exit code ${diagnose_exit_code}."
            echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
            exit ${diagnose_exit_code}
        fi
        echo "--- Outlier diagnosis finished successfully."

        # ▼▼▼ ここからが追加された部分 ▼▼▼
        # --- ステップ5: 局所環境の比較分析 ---
        echo ""
        echo "--- [Step 5/5] Running Environment Analysis..."
        python "${PROJECT_ROOT}/scripts/analyze_environment.py" \
            --checkpoint-dir "${OUTPUT_DIR}"

        env_analyze_exit_code=$?
        if [ ${env_analyze_exit_code} -ne 0 ]; then
            echo ""
            echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
            echo "!!! Environment analysis failed for ${RUN_NAME} with exit code ${env_analyze_exit_code}."
            echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
            exit ${env_analyze_exit_code}
        fi
        echo "--- Environment analysis finished successfully."
        # ▲▲▲ ここまでが追加された部分 ▲▲▲

        echo "--- Experiment ${RUN_NAME} completed."

    } > "${LOG_FILE}" 2>&1
    # --------------------
}


# --- ここから実行したい実験のパラメータを配列として定義 ---
# 各実験は "R_CUT 'HIDDEN_LAYERS' LOSS_ALPHA_E LOSS_BETA_F" の形式で1行ずつ記述
declare -a experiments
experiments=(
    # R_CUT=5.0


    "6.0 '20 20' 1.0 10"

)


# --- 並列実行のメインロジック ---
echo "Starting experiment suite. Max parallel jobs: ${MAX_JOBS}"
for params in "${experiments[@]}"; do
    # 現在実行中のジョブ数がMAX_JOBS以上なら、いずれかのジョブが終わるまで待つ
    # `wait -n` は bash 4.3以降で利用可能 (お使いの`bash-4.4`は対応しています)
    if [[ $(jobs -r -p | wc -l) -ge $MAX_JOBS ]]; then
        wait -n
    fi

    # 次の実験をバックグラウンドで実行 (&)
    # `eval` を使って、クォートされた引数 ('20 20'など) を正しく関数に渡す
    eval "run_experiment ${params}" &
done

# すべてのバックグラウンドジョブが終了するのを待つ
wait

echo ""
echo "========================================================================"
echo "--- All experiments finished successfully. ---"
echo "========================================================================"