import numpy as np
import matplotlib.pyplot as plt

def graphic_data(number_variables:int, x_values, y_values, name_x, name_y): 
    """
    Scatter plots of each input variable against the target.

    Args:
        number_variables (int): Number of feature columns to plot.
        x_values (array-like, shape (n_samples, n_features)): Feature matrix.
        y_values (array-like, shape (n_samples, 1) or (n_samples,)): Target values (first column is used if 2D).
        name_x (list[str]): Labels for each x-axis (one per feature).
        name_y (list[str] or tuple[str]): Label for y-axis (uses the first element).
    """
    number_cols = 3
    number_rows = int(number_variables/number_cols)
    
    fig, graf = plt.subplots(number_rows, number_cols, figsize = (6*number_rows, 2.5*number_cols), constrained_layout=True)
    for index in range(number_variables): 
        row, col = index // number_cols, index % number_cols
        graf[row, col].scatter(x_values[:, index], y_values[:, 0], alpha=0.5)
        graf[row, col].set(xlabel=f"{name_x[index]}\n", ylabel=name_y[0])
        
    plt.show()

def graphic_residue(residues):
    """
    Histogram of residuals.

    Args:
        residues (array-like): Residual values (real − predicted). NaNs are removed before plotting.

    Plots:
        A histogram with automatic binning and grid, titled "Distribuição dos Resíduos".
    """
    
    r = np.asarray(residues).ravel()
    r = r[~np.isnan(r)]
    
    fig, graf = plt.subplots(figsize = (6, 4), constrained_layout=True)
    graf.hist(r, bins='auto')
    graf.set(title="Distribuição dos Resíduos", 
             xlabel="Erro\n(Valor real − Valor predito)", ylabel="Frequência")
    graf.grid(True)
    plt.show()

def graphic_dispersion(test_data_dispersion, train_data_dispersion):
    """
    Predicted vs. actual scatter plots for test and training sets.

    Args:
        test_data_dispersion (array-like, shape (n_test, 2)): Columns = [y_true, y_pred] for test data.
        train_data_dispersion (array-like, shape (n_train, 2)): Columns = [y_true, y_pred] for training data.

    Plots:
        - Left: Test dispersion with identity (y=x) dashed line.
        - Right: Train dispersion with identity (y=x) dashed line.
    """
    
    if not isinstance(test_data_dispersion, np.ndarray): 
        test_data_dispersion = np.array(test_data_dispersion)
        
    if not isinstance(train_data_dispersion, np.ndarray): 
        train_data_dispersion = np.array(train_data_dispersion)

    fig, graf = plt.subplots(1, 2, figsize = (12, 4), constrained_layout=True)
    
    graf[0].scatter(test_data_dispersion[:, 0], test_data_dispersion[:, 1], s=5, alpha=0.7)
    graf[0].plot([min(test_data_dispersion[:, 0]), max(test_data_dispersion[:, 0])], 
                 [min(test_data_dispersion[:, 0]), max(test_data_dispersion[:, 0])], 'r--')
    graf[0].set(title="Dispersão dos Dados de Teste", xlabel="Valor real", ylabel="Valor predito")
    graf[0].grid(True)
    
    graf[1].scatter(train_data_dispersion[:, 0], train_data_dispersion[:, 1], s=5, alpha=0.7)
    graf[1].plot([min(train_data_dispersion[:, 0]), max(train_data_dispersion[:, 0])], 
                 [min(train_data_dispersion[:, 0]), max(train_data_dispersion[:, 0])], 'r--')
    graf[1].set(title="Dispersão dos Dados de Treinamento", xlabel="Valor real", ylabel="Valor predito")
    
    graf[1].grid(True)
    plt.show()
    
    
def graphic_correlation(correlation):
    """
    Line plot of correlation (R) across simulation rounds.

    Args:
        correlation (array-like, shape (n_rounds, 2)): Columns = [R_test, R_train] per round.

    Plots:
        A time-like series with two lines: test correlation and training correlation,
        with legend and grid for readability.
    """
    if not isinstance(correlation, np.ndarray): 
        correlation = np.array(correlation)
    
    number_simulations = len(correlation)
    fig, graf = plt.subplots(figsize = (6, 4), constrained_layout=True)
    
    graf.plot(np.arange(number_simulations), correlation[:, 0], label="Dados de Testes")
    graf.plot(np.arange(number_simulations), correlation[:, 1], label="Dados de Treinamento")
    
    graf.set(title="Correlação entre valores reais e preditos ao longo das simulações", 
             xlabel="Rodadas de Simulação", ylabel="Coeficiente de correlação (R)")
    graf.grid(True)
    graf.legend()
    
    plt.show()
