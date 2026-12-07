length_list=(64 128 256 512)
linear_algo_list=(1vsrest thresholding cost_sensitive)

for length in "${length_list[@]}"; do
    for algo in "${linear_algo_list[@]}"; do
        python3 main.py --config config/20_newsgroups_${length}/l2svm.yml --linear_technique ${algo} --multi_class
    done
    python3 main.py --config config/20_newsgroups_${length}/logistic.yml --multi_class
done
