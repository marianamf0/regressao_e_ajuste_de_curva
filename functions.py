import numpy as np
from sklearn.metrics import r2_score
from utils import (function_perceptron_logistic, function_derivate_perceptron_logistic, 
                   tanh, derivate_tanh_from_output)

def generate_results(quantity_of_data:int, quantity_of_train_data:int, correlations, r2_scores, residuals):
    """
    Print a concise summary of simulation metrics.

    Args:
        quantity_of_data (int): Total number of samples.
        quantity_of_train_data (int): Number of training samples.
        correlations (np.ndarray): Shape (n_rounds, 2). Columns = [R_test, R_train].
        r2_scores (np.ndarray): Shape (n_rounds, 2). Columns = [R2_test, R2_train].
        residuals (np.ndarray): Concatenated training residuals across rounds.

    Notes:
        Displays mean/variance/std of correlation and R² for train/test, and residual
        statistics (mean, variance, std, MAE, RMSE).
    """
    print("================ RESULTADOS ================")
    print(f"Total de dados: {quantity_of_data}")
    print(f"Treino: {quantity_of_train_data} | Teste: {quantity_of_data - quantity_of_train_data}")
    print(f"Coeficiente de Correlação Treino:")
    print(f"  Média = {np.mean(correlations[:, 1]):.4f}  |  Variância = {np.var(correlations[:, 1], ddof=0):.4f}  |  Desvio-padrão = {np.std(correlations[:, 1], ddof=0):.4f}")
    print(f"Coeficiente de Correlação Teste:")
    print(f"  Média = {np.mean(correlations[:, 0]):.4f}  |  Variância = {np.var(correlations[:, 0], ddof=0):.4f}  |  Desvio-padrão = {np.std(correlations[:, 0], ddof=0):.4f}")
    print("R² (Treino):")
    print(f"  Média = {np.mean(r2_scores[:, 1]):.4f}  |  Variância = {np.var(r2_scores[:, 1], ddof=0):.4f}  |  Desvio-padrão = {np.std(r2_scores[:, 1], ddof=0):.4f}")
    print("R² (Teste):")
    print(f"  Média = {np.mean(r2_scores[:, 0]):.4f}  |  Variância = {np.var(r2_scores[:, 0], ddof=0):.4f}  |  Desvio-padrão = {np.std(r2_scores[:, 0], ddof=0):.4f}")
    print("Resíduos:")
    print(f"  Média = {residuals.mean():.4f}  |  Variância = {residuals.var(ddof=0):.4f}  |  Desvio-padrão = {residuals.std(ddof=0):.4f}")
    print(f"  MAE = {np.mean(np.abs(residuals)):.4f}    |  RMSE = {np.sqrt(np.mean(residuals**2)):.4f}")

def simulate_regression(x_values, y_values, training_data_rate:float=0.7, 
                        number_simulations:int=100, verbose:bool = False): 
    """
    Repeated train/test evaluation of a linear regression model with an explicit intercept.

    On each of `number_simulations` rounds, the data are randomly split into train/test.
    A bias (ones) column is prefixed to X, coefficients are estimated via `np.linalg.pinv`,
    predictions are made for train and test, and metrics/dispersion pairs are aggregated.

    Args:
        x_values (np.ndarray): Feature matrix of shape (n_samples, n_features).
        y_values (np.ndarray): Target array of shape (n_samples,) or (n_samples, 1).
        training_data_rate (float): Fraction of samples used for training in each split.
        number_simulations (int): Number of random train/test splits.
        verbose (bool): If True, prints a metrics summary via `generate_results`.

    Returns:
        tuple:
            residuals (np.ndarray): Training residuals concatenated across rounds.
            correlations (np.ndarray): Array of shape (n_rounds, 2) with [R_test, R_train].
            test_data_dispersion (array-like): Rows [y_true, y_pred] for all test predictions.
            train_data_dispersion (array-like): Rows [y_true, y_pred] for all train predictions.
    """
    
    quantity_of_data=x_values.shape[0]
    x_values = np.hstack([np.ones((quantity_of_data, 1)), x_values])
    
    quantity_of_train_data = int(np.floor(quantity_of_data*training_data_rate))

    residuals, correlations, test_data_dispersion, train_data_dispersion, r2_scores = [], [], [], [], []
    
    for _ in range(number_simulations): 
        index_data = np.random.permutation(quantity_of_data)
        x_shuff, y_shuff = x_values[index_data], y_values[index_data]
        
        x_train, x_test = x_shuff[:quantity_of_train_data], x_shuff[quantity_of_train_data:]
        y_train, y_test = y_shuff[:quantity_of_train_data], y_shuff[quantity_of_train_data:]
        
        weight = np.linalg.pinv(x_train) @ y_train
        y_pred_test = x_test @ weight
        y_pred_train = x_train @ weight
        
        residuals.extend((y_train - y_pred_train).tolist())
        test_data_dispersion.extend(np.column_stack((y_test, y_pred_test)))
        train_data_dispersion.extend(np.column_stack((y_train, y_pred_train)))
        
        corr_train = np.corrcoef(y_train, y_pred_train)[0,1]
        corr_test  = np.corrcoef(y_test, y_pred_test)[0,1]
        correlations.append([corr_test, corr_train])
        
        r2_train = r2_score(y_train, y_pred_train)
        r2_test  = r2_score(y_test,  y_pred_test)
        r2_scores.append([r2_test, r2_train])
        
    correlations = np.array(correlations)
    residuals = np.array(residuals)
    r2_scores = np.array(r2_scores)
    
    if verbose: 
        generate_results(quantity_of_data, quantity_of_train_data, correlations, r2_scores, residuals)
        
    return residuals, correlations, test_data_dispersion, train_data_dispersion


def simulation_perceptron_logistic(x_values, y_values, training_data_rate:float=0.7, number_of_rounds:int=10, epoch_numbers:int=100, 
                                   number_neurons:int = 1, learning_rate:float=0.01, verbose:bool = False): 
    """
    Single-layer perceptron with bipolar-sigmoid activation (φ(z)=tanh(z/2)) trained by SGD.

    Workflow per round:
      1) Train/test split.
      2) Z-score standardization using train statistics.
      3) Add bias as +1 in the first column.
      4) SGD with per-sample updates on φ; targets are scaled to [-1, 1].
      5) Predictions are mapped back to the original target scale for evaluation.

    Args:
        x_values (np.ndarray): (n_samples, n_features) feature matrix.
        y_values (np.ndarray): (n_samples,) continuous target.
        training_data_rate (float): Train split fraction per round.
        number_of_rounds (int): Number of random splits to train/evaluate.
        epoch_numbers (int): Number of SGD epochs per round.
        number_neurons (int): Output dimension (typically 1 for regression).
        learning_rate (float): SGD step size.
        verbose (bool): If True, prints a metrics summary.

    Returns:
        tuple: (residuals, correlations, test_data_dispersion, train_data_dispersion)
            where dispersion arrays store [y_true, y_pred] rows for each set.
    """
    
    quantity_of_data, number_features = x_values.shape
    quantity_of_train_data = int(np.floor(quantity_of_data*training_data_rate))
    quantity_of_test_data = quantity_of_data - quantity_of_train_data
    
    y_min, y_max = y_values.min(), y_values.max()
    y_values_norm = 2*(y_values - y_min)/(y_max - y_min) - 1
    
    residuals, correlations, test_data_dispersion, train_data_dispersion, r2_scores = [], [], [], [], []
    for _ in range(number_of_rounds): 
        index_data = np.random.permutation(quantity_of_data)
        x_shuff, y_shuff = x_values[index_data], y_values_norm[index_data]
        
        x_train, x_test = x_shuff[:quantity_of_train_data], x_shuff[quantity_of_train_data:]
        y_train, y_test = y_shuff[:quantity_of_train_data], y_shuff[quantity_of_train_data:]
        
        mean_x_train = x_train.mean(axis=0)
        std_x_train = x_train.std(axis=0, ddof=0)
        std_x_train[std_x_train == 0] = 1.0
        normalized_x_train = (x_train - mean_x_train) / std_x_train
        normalized_x_test = (x_test - mean_x_train) / std_x_train

        normalized_x_train_b = np.concatenate([np.ones((quantity_of_train_data, 1)), normalized_x_train], axis=1)
        normalized_x_test_b = np.concatenate([np.ones((quantity_of_test_data, 1)), normalized_x_test], axis=1)
        
        weight = 0.01 * np.random.randn(number_neurons, number_features + 1)

        for _ in range(epoch_numbers): 
            order = np.random.permutation(quantity_of_train_data)
            
            for tt in order:
                x_value = normalized_x_train_b[tt]
                y_value = y_train[tt]
                y_pred = function_perceptron_logistic(weight @ x_value)
                
                erro = y_value - y_pred
                DDi = erro * function_derivate_perceptron_logistic(y_pred)
                
                weight += learning_rate*(DDi[:, None] * x_value[None, :])
            
        yhat_pred_test = function_perceptron_logistic(normalized_x_test_b @ weight.T)
        yhat_pred_train = function_perceptron_logistic(normalized_x_train_b @ weight.T)
        
        y_pred_train = (yhat_pred_train + 1)/2 * (y_max - y_min) + y_min
        y_pred_test = (yhat_pred_test + 1)/2 * (y_max - y_min) + y_min
        
        y_train_real = (y_train + 1)/2 * (y_max - y_min) + y_min
        y_test_real = (y_test + 1)/2 * (y_max - y_min) + y_min
        
        residuals.extend((y_train_real.ravel() - y_pred_train.ravel()).tolist())
        test_data_dispersion.extend(np.column_stack((y_test_real, y_pred_test)))
        train_data_dispersion.extend(np.column_stack((y_train_real, y_pred_train)))
        
        corr_train = np.corrcoef(y_train_real.ravel(), y_pred_train.ravel())[0,1]
        corr_test  = np.corrcoef(y_test_real.ravel(), y_pred_test.ravel())[0,1]
        correlations.append([corr_test, corr_train])
        
        r2_train = r2_score(y_train_real, y_pred_train)
        r2_test  = r2_score(y_test_real,  y_pred_test)
        r2_scores.append([r2_test, r2_train])
            
    correlations = np.array(correlations)
    residuals = np.array(residuals)
    r2_scores = np.array(r2_scores)
    
    if verbose: 
        generate_results(quantity_of_data, quantity_of_train_data, correlations, r2_scores, residuals)
        
    return residuals, correlations, test_data_dispersion, train_data_dispersion
    

def simulation_mlp_tanh(x_values, y_values, training_data_rate:float=0.7, 
    number_of_rounds:int=10, epoch_numbers:int=100, number_neurons:int = 1, 
    number_hidden_neurons:int=10, learning_rate:float=0.01, verbose:bool = False): 
    """
    One-hidden-layer MLP with tanh activations trained by SGD (per-sample).

    Pipeline per round:
      - Train/test split and z-score standardization (train stats).
      - Bias (+1) concatenated to inputs.
      - Forward: tanh hidden → tanh output; targets normalized to [-1, 1].
      - Backprop: derivatives via output (1 − y²).
      - Metrics computed after mapping predictions back to the original target scale.

    Args:
        x_values (np.ndarray): (n_samples, n_features) features.
        y_values (np.ndarray): (n_samples,) continuous target.
        training_data_rate (float): Train fraction per split.
        number_of_rounds (int): Number of random splits.
        epoch_numbers (int): SGD epochs per split.
        number_neurons (int): Output width (typically 1).
        number_hidden_neurons (int): Hidden layer size.
        learning_rate (float): Learning rate.
        verbose (bool): If True, prints a metrics summary.

    Returns:
        tuple: (residuals, correlations, test_data_dispersion, train_data_dispersion).
    """

    quantity_of_data, number_features = x_values.shape
    quantity_of_train_data = int(np.floor(quantity_of_data*training_data_rate))
    quantity_of_test_data = quantity_of_data - quantity_of_train_data
    
    y_min, y_max = y_values.min(), y_values.max()
    y_values_norm = 2*(y_values - y_min)/(y_max - y_min) - 1
    
    residuals, correlations, test_data_dispersion, train_data_dispersion, r2_scores = [], [], [], [], []
    for _ in range(number_of_rounds): 
        index_data = np.random.permutation(quantity_of_data)
        x_shuff, y_shuff = x_values[index_data], y_values_norm[index_data]
        
        x_train, x_test = x_shuff[:quantity_of_train_data], x_shuff[quantity_of_train_data:]
        y_train, y_test = y_shuff[:quantity_of_train_data], y_shuff[quantity_of_train_data:]
        
        mean_x_train = x_train.mean(axis=0)
        std_x_train = x_train.std(axis=0, ddof=0)
        std_x_train[std_x_train == 0] = 1.0
        x_train = (x_train - mean_x_train) / std_x_train
        x_test = (x_test - mean_x_train) / std_x_train

        x_train_b = np.concatenate([np.ones((quantity_of_train_data, 1)), x_train], axis=1)
        x_test_b = np.concatenate([np.ones((quantity_of_test_data, 1)), x_test], axis=1)
        
        weight1 = 0.1 * np.random.randn(number_hidden_neurons, number_features + 1)
        weight2 = 0.1 * np.random.randn(number_neurons, number_hidden_neurons + 1)
        
        for _ in range(epoch_numbers):
            order = np.random.permutation(quantity_of_train_data)
            
            for tt in order:
                x_value = x_train_b[tt]
                y_value = y_train[tt]
                y_pred_h = tanh(weight1 @ x_value)
                
                y_pred_hb = np.concatenate([[1.0], y_pred_h])
                y_pred_o = tanh(weight2 @ y_pred_hb) 
            
                d_o = (y_value - y_pred_o) * derivate_tanh_from_output(y_pred_o)    
                d_h = derivate_tanh_from_output(y_pred_h) * (weight2[:, 1:].T @ d_o)
                
                weight2 += learning_rate*(d_o[:, None] * y_pred_hb[None, :])
                weight1 += learning_rate*(d_h[:, None] * x_value[None, :]) 
         
        yhat_pred_train = tanh(weight2 @ np.c_[np.ones(quantity_of_train_data), tanh(x_train_b @ weight1.T) ].T).T
        yhat_pred_test = tanh(weight2 @ np.c_[np.ones(quantity_of_test_data), tanh(x_test_b @ weight1.T) ].T).T
            
        y_pred_train = (yhat_pred_train + 1)/2 * (y_max - y_min) + y_min
        y_pred_test = (yhat_pred_test + 1)/2 * (y_max - y_min) + y_min
        
        y_train_real = (y_train + 1)/2 * (y_max - y_min) + y_min
        y_test_real = (y_test + 1)/2 * (y_max - y_min) + y_min
        
        residuals.extend((y_train_real.ravel() - y_pred_train.ravel()).tolist())
        test_data_dispersion.extend(np.column_stack((y_test_real, y_pred_test)))
        train_data_dispersion.extend(np.column_stack((y_train_real, y_pred_train)))
        
        corr_train = np.corrcoef(y_train_real.ravel(), y_pred_train.ravel())[0,1]
        corr_test  = np.corrcoef(y_test_real.ravel(), y_pred_test.ravel())[0,1]
        correlations.append([corr_test, corr_train])
        
        r2_train = r2_score(y_train_real, y_pred_train)
        r2_test  = r2_score(y_test_real,  y_pred_test)
        r2_scores.append([r2_test, r2_train])
            
    correlations = np.array(correlations)
    residuals = np.array(residuals)
    r2_scores = np.array(r2_scores)
    
    if verbose: 
        generate_results(quantity_of_data, quantity_of_train_data, correlations, r2_scores, residuals)
        
    return residuals, correlations, test_data_dispersion, train_data_dispersion


def simulation_mlp_with_two_hidden_layer(x_values, y_values, training_data_rate:float=0.7, 
    number_of_rounds:int=10, epoch_numbers:int=100, number_neurons:int = 1, 
    number_hidden_neurons:int=10, number_hidden_neurons2:int=10, learning_rate:float=0.01, verbose:bool = False): 
    """
    Two-hidden-layer MLP with tanh activations trained by SGD (per-sample).

    Architecture: Input → tanh(H1) → tanh(H2) → tanh(Output)  
    Training loop per round:
      - Random train/test split; z-score standardization from train.
      - Bias (+1) concatenated to each layer input.
      - Forward pass through H1, H2, and output; targets scaled to [-1, 1].
      - Backprop with derivatives (1 − y²) and per-sample updates.
      - Predictions rescaled to original target units for metrics.

    Args:
        x_values (np.ndarray): (n_samples, n_features).
        y_values (np.ndarray): (n_samples,) continuous target.
        training_data_rate (float): Train fraction per split.
        number_of_rounds (int): Number of random splits.
        epoch_numbers (int): SGD epochs per split.
        number_neurons (int): Output width (1 for regression).
        number_hidden_neurons (int): First hidden layer width.
        number_hidden_neurons2 (int): Second hidden layer width.
        learning_rate (float): Learning rate.
        verbose (bool): If True, prints a metrics summary.

    Returns:
        tuple: (residuals, correlations, test_data_dispersion, train_data_dispersion)
            with dispersion arrays storing [y_true, y_pred] rows for test/train respectively.
    """
    
    quantity_of_data, number_features = x_values.shape
    quantity_of_train_data = int(np.floor(quantity_of_data*training_data_rate))
    quantity_of_test_data = quantity_of_data - quantity_of_train_data
    
    y_min, y_max = y_values.min(), y_values.max()
    y_values_norm = 2*(y_values - y_min)/(y_max - y_min) - 1
    
    residuals, correlations, test_data_dispersion, train_data_dispersion, r2_scores = [], [], [], [], []
    for _ in range(number_of_rounds): 
        index_data = np.random.permutation(quantity_of_data)
        x_shuff, y_shuff = x_values[index_data], y_values_norm[index_data]
        
        x_train, x_test = x_shuff[:quantity_of_train_data], x_shuff[quantity_of_train_data:]
        y_train, y_test = y_shuff[:quantity_of_train_data], y_shuff[quantity_of_train_data:]
        
        mean_x_train = x_train.mean(axis=0)
        std_x_train = x_train.std(axis=0, ddof=0)
        std_x_train[std_x_train == 0] = 1.0
        x_train = (x_train - mean_x_train) / std_x_train
        x_test = (x_test - mean_x_train) / std_x_train

        x_train_b = np.concatenate([np.ones((quantity_of_train_data, 1)), x_train], axis=1)
        x_test_b = np.concatenate([np.ones((quantity_of_test_data, 1)), x_test], axis=1)
        
        weight1 = 0.1 * np.random.randn(number_hidden_neurons, number_features + 1)
        weight2 = 0.1 * np.random.randn(number_hidden_neurons2, number_hidden_neurons + 1)
        weight3 = 0.1 * np.random.randn(number_neurons, number_hidden_neurons2 + 1)

        for _ in range(epoch_numbers):
            order = np.random.permutation(quantity_of_train_data)
            
            for tt in order:
                x_value = x_train_b[tt]
                y_value = y_train[tt]
                
                y_pred_h1  = tanh(weight1 @ x_value)
                y_pred_h1b = np.concatenate([[1.0], y_pred_h1])
                y_pred_h2  = tanh(weight2 @ y_pred_h1b)
                y_pred_h2b = np.concatenate([[1.0], y_pred_h2])
                y_pred_o   = tanh(weight3 @ y_pred_h2b)
                
                d_o  = (y_value - y_pred_o) * derivate_tanh_from_output(y_pred_o)
                d_h2 = derivate_tanh_from_output(y_pred_h2) * (weight3[:,1:].T @ d_o) 
                d_h1 = derivate_tanh_from_output(y_pred_h1) * (weight2[:,1:].T @ d_h2)
            
                weight3 += learning_rate * (d_o[:,  None] * y_pred_h2b[None, :])
                weight2 += learning_rate * (d_h2[:, None] * y_pred_h1b[None, :])
                weight1 += learning_rate * (d_h1[:, None] * x_value[None, :])
        
        H1_tr  = tanh(x_train_b @ weight1.T)                       # (Ntr,H1)
        H1b_tr = np.c_[np.ones((quantity_of_train_data,1)), H1_tr]                         # (Ntr,H1+1)
        H2_tr  = tanh(H1b_tr @ weight2.T)                          # (Ntr,H2)
        H2b_tr = np.c_[np.ones((quantity_of_train_data,1)), H2_tr]                         # (Ntr,H2+1)
        yhat_pred_train = tanh(H2b_tr @ weight3.T)
        
        H1_te  = tanh(x_test_b @ weight1.T)                        # (Nte,H1)
        H1b_te = np.c_[np.ones((quantity_of_test_data,1)), H1_te]                          # (Nte,H1+1)
        H2_te  = tanh(H1b_te @ weight2.T)                          # (Nte,H2)
        H2b_te = np.c_[np.ones((quantity_of_test_data,1)), H2_te]                          # (Nte,H2+1)
        yhat_pred_test = tanh(H2b_te @ weight3.T)
        
        y_pred_train = (yhat_pred_train + 1)/2 * (y_max - y_min) + y_min
        y_pred_test = (yhat_pred_test + 1)/2 * (y_max - y_min) + y_min
        
        y_train_real = (y_train + 1)/2 * (y_max - y_min) + y_min
        y_test_real = (y_test + 1)/2 * (y_max - y_min) + y_min
        
        residuals.extend((y_train_real.ravel() - y_pred_train.ravel()).tolist())
        test_data_dispersion.extend(np.column_stack((y_test_real, y_pred_test)))
        train_data_dispersion.extend(np.column_stack((y_train_real, y_pred_train)))
        
        corr_train = np.corrcoef(y_train_real.ravel(), y_pred_train.ravel())[0,1]
        corr_test  = np.corrcoef(y_test_real.ravel(), y_pred_test.ravel())[0,1]
        correlations.append([corr_test, corr_train])
        
        r2_train = r2_score(y_train_real, y_pred_train)
        r2_test  = r2_score(y_test_real,  y_pred_test)
        r2_scores.append([r2_test, r2_train])
            
    correlations = np.array(correlations)
    residuals = np.array(residuals)
    r2_scores = np.array(r2_scores)
    
    if verbose: 
        generate_results(quantity_of_data, quantity_of_train_data, correlations, r2_scores, residuals)
        
    return residuals, correlations, test_data_dispersion, train_data_dispersion


    
    
        
    
    