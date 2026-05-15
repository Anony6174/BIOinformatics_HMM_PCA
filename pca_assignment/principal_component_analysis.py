import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def main():
    # Read the datasets
    expr_df = pd.read_csv('data/gene_expression_data.tsv.gz', delimiter='\t')
    expr_df.columns = [col.strip() for col in expr_df.columns]
    
    class_labels = pd.read_csv('data/sample_labels.tsv', header=None).iloc[:, 0]

    # Gene expression values for XBP1 and GATA3
    gata3_vals = expr_df['4359'].to_numpy()
    xbp1_vals = expr_df['4404'].to_numpy()

    # Assign colors based on labels (1 -> red, 0 -> black)
    point_colors = ['red' if lbl == 1 else 'black' for lbl in class_labels]

    # --- Part 1: Scatter Plot ---
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(gata3_vals, xbp1_vals, color=point_colors, alpha=0.75, linewidths=0)
    ax.set_xlabel('Expression of GATA3')
    ax.set_ylabel('Expression of XBP1')
    ax.set_title('a', loc='left', weight='bold')
    plt.show()

    # --- Part 2: Principal Component Analysis (PCA) ---
    # Construct 2D data matrix
    matrix_2d = np.vstack((gata3_vals, xbp1_vals)).T
    
    # Center the data
    mean_centered_data = matrix_2d - np.mean(matrix_2d, axis=0)
    
    # SVD for PCA
    u, s, vh = np.linalg.svd(mean_centered_data, full_matrices=False)
    
    # First principal component
    first_pc = vh[0, :]
    
    # Projections onto PC1
    proj_pc1 = np.dot(mean_centered_data, first_pc)

    # --- Part 3: 1D Projection Plot ---
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    np.random.seed(100)
    
    def render_jittered_points(x_data, y_val, color_code):
        y_jitter = np.random.uniform(-0.12, 0.12, size=len(x_data))
        ax2.scatter(x_data, np.full_like(x_data, y_val) + y_jitter, c=color_code, alpha=0.75, linewidths=0)

    # Plot groups
    render_jittered_points(proj_pc1[class_labels == 1], 1, 'red')
    render_jittered_points(proj_pc1[class_labels == 0], 2, 'black')
    render_jittered_points(proj_pc1, 3, point_colors)

    ax2.set_yticks([1, 2, 3])
    ax2.set_yticklabels(['ER+', 'ER-', 'All'])
    ax2.set_xlabel('Principal Component 1')
    ax2.set_title('c', loc='left', weight='bold')
    plt.show()

    print("Finished running PCA and generating plots.")

if __name__ == '__main__':
    main()
