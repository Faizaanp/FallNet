import matplotlib.pyplot as plt
import numpy as np
import os

def plot_figure_5():
    labels = ['ONNX FP32', 'ONNX INT8 (PTQ)', 'ONNX INT8-DR']
    window_f1 = [0.7157, 0.7111, 0.7157]
    window_f1_err = [0.0150, 0.0102, 0.0147]
    
    trial_f1 = [0.9892, 0.9872, 0.9883]
    trial_f1_err = [0.0029, 0.0047, 0.0032]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    rects1 = ax.bar(x - width/2, window_f1, width, yerr=window_f1_err, label='Window-level F1', capsize=5, color='#4c72b0')
    rects2 = ax.bar(x + width/2, trial_f1, width, yerr=trial_f1_err, label='Trial-level F1', capsize=5, color='#dd8452')

    ax.set_ylabel('F1 Score')
    ax.set_title('Quantization Impact on F1 Score (6-seed mean ± std)')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim([0.6, 1.05])
    ax.legend(loc='upper right')

    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.4f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 15),
                        textcoords='offset points',
                        ha='center', va='bottom', fontsize=9)

    autolabel(rects1)
    autolabel(rects2)

    fig.tight_layout()
    out_dir = r'e:\project\paper1\images'
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'figure_5_quantization.png')
    plt.savefig(out_path, dpi=300)
    print(f'Saved {out_path}')

if __name__ == '__main__':
    plot_figure_5()
