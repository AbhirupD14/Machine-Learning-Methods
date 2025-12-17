import numpy as np
import time
import matplotlib.pyplot as plt
from matplotlib import colors
import argparse
from architecture import NeuralNet
parser = argparse.ArgumentParser()

parser.add_argument("--q")
args = parser.parse_args()

intensities = []
symmetries = []
labels = []

def compute_intensity(image):
    H, W = image.shape
    return np.sum(image) / (2*H * W)

def compute_symmetry(image):
    H, W = image.shape
    flipped = np.flipud(image)  
    sym_val = 1 - (np.sum(np.abs(image - flipped)) / ( H * W))
    return np.clip(sym_val, 0, 1)

def build_features():
    data = []
    for symmetry, intensity, label in zip(symmetries, intensities, labels):
        data.append(np.array([1, symmetry, intensity, label]))
    return data

def find_shift(min_val, max_val):
    return -(min_val + max_val)/2

def find_scale(min_val, max_val):
    return 2/(max_val - min_val)

def init(data_path):
    intensities.clear()
    symmetries.clear()
    labels.clear()

    with open(data_path, "r") as f:
        for line in f:
            values = list(map(float, line.split()))
            pixels = np.array(values[1:])
            size = int(np.sqrt(len(pixels)))
            image = pixels.reshape((size, size))
            label = 1 if int(values[0])== 1 else -1

            intensity = compute_intensity(image)
            symmetry = compute_symmetry(image)
            intensities.append(intensity)
            symmetries.append(symmetry)
            labels.append(label)

    min_sym = min(symmetries)
    max_sym = max(symmetries)

    min_inten = min(intensities)
    max_inten = max(intensities)
    
    shift_sym = find_shift(min_sym, max_sym)
    scale_sym = find_scale(min_sym, max_sym)

    shift_inten = find_shift(min_inten, max_inten)
    scale_inten = find_scale(min_inten, max_inten)

    for i, (inten, sym, label) in enumerate(zip(intensities, symmetries, labels)):
        inten = (inten + shift_inten) * scale_inten
        sym = (sym + shift_sym) * scale_sym

        intensities[i] = inten
        symmetries[i] = sym
    return build_features()

def insample_error(labels, datapoints, nn):
    activations, _ = nn.forwardPass(datapoints)
    outputs = activations[-1]
    
    inner = (outputs - labels)**2
    mse = np.sum(inner)

    return mse/(4*(len(datapoints)))

def plotProb2(nn, dataTest, E_ins, num_epochs, filename_prefix="Prob2a"):
    num_recordings = len(E_ins)
    recording_interval = num_epochs / num_recordings
    epoch_numbers = np.arange(0, num_epochs, recording_interval)[:num_recordings]
    
    plt.figure(figsize=(10, 6))
    plt.plot(epoch_numbers, E_ins)
    plt.xlabel("Epochs", fontsize=12)
    if filename_prefix in ["Prob2c", "Prob2c-2"]:
        plt.ylabel("E_aug (Augmented error)", fontsize=12)
        plt.title("Augmented Error vs Epochs", fontsize=14)
    else:
        plt.ylabel("E_in (In-sample error)", fontsize=12)
        plt.title("In-sample Error vs Epochs", fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{filename_prefix}_Ein.png", dpi=150)
    plt.close()
    
    print(f"Total epochs trained: {num_epochs}")
    print(f"Final E_in: {E_ins[-1]:.6f}")

    # Test set evaluation
    n = len(dataTest)
    datapoints_test = np.zeros((n, 2))
    ys_test = np.zeros((n, 1))

    for idx, point in enumerate(dataTest):
        datapoints_test[idx] = point[1:3]
        ys_test[idx] = point[-1]

    nn.setFinalTransform("sign")

    acts, _ = nn.forwardPass(datapoints_test)
    pred = acts[-1].flatten()

    true = ys_test.flatten()
    correct_mask = (pred == true)

    # Separate by true class
    class_pos = (true == 1)
    class_neg = (true == -1)

    # Create decision boundary grid
    x_min, x_max = datapoints_test[:, 0].min() - 0.5, datapoints_test[:, 0].max() + 0.5
    y_min, y_max = datapoints_test[:, 1].min() - 0.5, datapoints_test[:, 1].max() + 0.5

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300)
    )
    grid = np.c_[xx.ravel(), yy.ravel()]

    grid_acts, _ = nn.forwardPass(grid)
    Z = grid_acts[-1].reshape(xx.shape)

    plt.figure(figsize=(10, 8))

    cmap = colors.ListedColormap(["#ffcccc", "#ccccff"]) 
    plt.contourf(xx, yy, Z, levels=[-1, 0, 1], cmap=cmap, alpha=0.6)

    plt.scatter(datapoints_test[class_pos, 0], datapoints_test[class_pos, 1],
                c='blue', marker='o', s=100, edgecolors='black', linewidths=1.5,
                label='GT = +1', alpha=0.8)
    plt.scatter(datapoints_test[class_neg, 0], datapoints_test[class_neg, 1],
                c='red', marker='o', s=100, edgecolors='black', linewidths=1.5,
                label='GT = -1', alpha=0.8)

    plt.xlabel("Symmetry", fontsize=12)
    plt.ylabel("Intensity", fontsize=12)
    plt.title("Decision Boundary\n(Light Red=-1 region, Light Blue=+1 region)", fontsize=14)
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{filename_prefix}_Boundary.png", dpi=150)
    plt.close()

    accuracy = np.sum(correct_mask) / len(correct_mask) * 100
    print(f"\nTest Accuracy: {accuracy:.2f}%")
    print(f"Correct: {np.sum(correct_mask)}/{len(correct_mask)}")
    
    return accuracy

def aug_error(labels, datapoints, lmbda, nn):
    activations, _ = nn.forwardPass(datapoints)
    outputs = activations[-1]
    
    inner = (outputs - labels)**2
    mse = np.sum(inner) / (4 * len(datapoints))
    
    weight_sum = 0
    for l in range(1, len(nn.getDims())):
        prev_dim = nn.getDims()[l-1] + 1
        cur_dim = nn.getDims()[l]
        w_start = nn.getLayerSegments()[l-1]
        
        # Get weight matrix for this layer
        W = np.array(nn.getWeights()[w_start : w_start + cur_dim * prev_dim]).reshape(cur_dim, prev_dim)
        
        # Only sum squared weights, not bias (last column)
        weight_sum += np.sum(W[:, :-1]**2)
    
    penalty = (lmbda / len(datapoints)) * weight_sum
    
    return mse + penalty

path = "../Data/DigitsData.txt"
data = init(path)
np.random.shuffle( data )
N = 300
dataTrain = data[:N]
dataTest = data[N:]

m = 10
dims = [2, m, 1]
nn = NeuralNet( dims, "identity", True )
n = len(dataTrain)

datapoints = np.zeros((n, 2))
ys = np.zeros((n,1))

for idx, point in enumerate(dataTrain):
    datapoints[idx] = point[1:3]
    ys[idx] = point[-1]

if args.q in ["2a", "all"]:
    # Forward pass and Backprop are batched. Setting batch size to 1 is basically SGD
    # Setting batch size to less than dataTrain size because this pc doesn't have enough ram for 300.
    eta = 0.01
    batch_size = 300
    num_epochs = 2000000
    alpha = 1.03
    beta = 0.7
    vlr = True
    E_ins = []
    start = time.time()
    print("Starting training")
    for epoch in range(num_epochs):
        if epoch % 1000 == 0:
            print(f"Starting epoch: {epoch}")
        indices = np.random.permutation(len(dataTrain))
        for i in range(0, len(dataTrain), batch_size):
            batch_idx = indices[i: i + batch_size]    
            
            # Store old weights for VLR
            old_weights = nn.getWeights().copy()
            
            activations_before, signals_before = nn.forwardPass(datapoints[batch_idx])
            original_error = insample_error(ys[batch_idx], datapoints[batch_idx], nn)
            
            gradient = nn.backProp(activations_before, signals_before, eta, ys[batch_idx])

            updated_error = insample_error(ys[batch_idx], datapoints[batch_idx], nn)
            
            if vlr:
                # VLR: accept or reject the update
                if updated_error < original_error:
                    eta *= alpha
                    E_ins.append(updated_error)
                else:
                    nn.setAllWeights(old_weights)
                    eta *= beta
                    E_ins.append(original_error)
            else:
                E_ins.append(original_error)

    end = time.time()
    print(f"Time taken {end-start} seconds")
    plotProb2(nn, dataTest, E_ins, num_epochs, filename_prefix="Prob2a")

if args.q in ["2b", "all"]:
    # 2b
    eta = 0.01
    num_iterations = 20000000
    N = len(dataTrain)
    nn = NeuralNet( dims, "identity", True )
    E_ins = []
    start = time.time()
    print("Starting SGD training")

    for iteration in range(num_iterations):
        if iteration % 10000 == 0:
            print(f"Iteration: {iteration}/{num_iterations}")
        
        idx = np.random.randint(0, N)
        
        activations, signals = nn.forwardPass(datapoints[idx:idx+1])
        nn.backProp(activations, signals, eta, ys[idx:idx+1])
        
        if iteration % N == 0:
            error = insample_error(ys, datapoints, nn)
            E_ins.append(error)

    end = time.time()
    num_epochs = num_iterations / N
    print(f"Time taken: {end-start:.2f} seconds")
    print(f"Epochs trained: {num_epochs:.1f}")

    plotProb2(nn, dataTest, E_ins, num_epochs, filename_prefix="Prob2b")

if args.q in ["2c", "all"]:
    # 2c - VLR with augmented error and weight decay
    eta = 0.01
    nn = NeuralNet( dims, "identity", True )
    batch_size = 300
    num_epochs = 2000000
    alpha = 1.01 
    beta = 0.95   
    eta_min = 1e-6
    E_ins = []
    lmbda = 0.01 / len(dataTrain) 

    start = time.time()
    print("Starting VLR training with weight decay")
    print(f"Initial eta: {eta}, lambda: {lmbda}")

    for epoch in range(num_epochs):
        if epoch % 500 == 0:
            print(f"Epoch: {epoch}, eta: {eta:.8f}")
        
        indices = np.random.permutation(len(dataTrain))
        
        for i in range(0, len(dataTrain), batch_size):
            batch_idx = indices[i: i + batch_size]
            
            # Store old weights for VLR
            old_weights = nn.getWeights().copy()
            
            original_error = aug_error(ys[batch_idx], datapoints[batch_idx], lmbda, nn)
            
            activations, signals = nn.forwardPass(datapoints[batch_idx])
            nn.backProp(activations, signals, eta, ys[batch_idx], lmbda)
            
            updated_error = aug_error(ys[batch_idx], datapoints[batch_idx], lmbda, nn)
            
            # VLR: accept or reject the update
            if updated_error < original_error:
                eta *= alpha
            else:
                nn.setAllWeights(old_weights)
                eta = max(eta * beta, eta_min)
        
        if epoch % 10 == 0:
            error = aug_error(ys, datapoints, lmbda, nn)
            E_ins.append(error)

    end = time.time()
    print(f"Time taken: {end-start:.2f} seconds")
    print(f"Final eta: {eta:.8f}")
    print(f"Final E_aug: {E_ins[-1]:.6f}")

    plotProb2(nn, dataTest, E_ins, num_epochs, filename_prefix="Prob2c")

    eta = 0.01
    lmbda = 0.01/len(dataTrain)
    nn = NeuralNet( dims, "identity", True )
    num_iterations = 20000000
    N = len(dataTrain)
    E_ins = []
    start = time.time()
    print("Starting SGD training")

    for iteration in range(num_iterations):
        if iteration % 10000 == 0:
            print(f"Iteration: {iteration}/{num_iterations}")
        
        idx = np.random.randint(0, N)
        
        activations, signals = nn.forwardPass(datapoints[idx:idx+1])
        nn.backProp(activations, signals, eta, ys[idx:idx+1])
        
        if iteration % N == 0:
            error = aug_error(ys, datapoints, lmbda, nn)
            E_ins.append(error)

    end = time.time()
    num_epochs = num_iterations / N
    print(f"Time taken: {end-start:.2f} seconds")
    print(f"Epochs trained: {num_epochs:.1f}")

    plotProb2(nn, dataTest, E_ins, num_epochs, filename_prefix="Prob2c-2")

if args.q in ["2d" or "all"]:

    # Split into train (250), validation (50), test (rest)
    N_train = 250
    N_val = 50
    dataTrain = data[:N_train]
    dataVal = data[N_train:N_train + N_val]
    dataTest = data[N_train + N_val:]

    m = 10
    dims = [2, m, 1]
    nn = NeuralNet(dims, "identity", True)
    n = len(dataTrain)

    datapoints = np.zeros((n, 2))
    ys = np.zeros((n, 1))
    for idx, point in enumerate(dataTrain):
        datapoints[idx] = point[1:3]
        ys[idx] = point[-1]

    n_val = len(dataVal)
    datapoints_val = np.zeros((n_val, 2))
    ys_val = np.zeros((n_val, 1))
    for idx, point in enumerate(dataVal):
        datapoints_val[idx] = point[1:3]
        ys_val[idx] = point[-1]

    n_test = len(dataTest)
    datapoints_test = np.zeros((n_test, 2))
    ys_test = np.zeros((n_test, 1))
    for idx, point in enumerate(dataTest):
        datapoints_test[idx] = point[1:3]
        ys_test[idx] = point[-1]

    eta = 0.01
    batch_size = 250
    num_epochs = 2000000
    alpha = 1.03
    beta = 0.7
    vlr = True

    patience = 100
    min_delta = 1e-5
    best_val_error = float('inf')
    best_weights = None
    best_epoch = 0
    epochs_without_improvement = 0

    E_ins = []
    E_vals = []
    start = time.time()
    print("Starting training")

    for epoch in range(num_epochs):
        if epoch % 1000 == 0:
            print(f"Starting epoch: {epoch}")
        
        indices = np.random.permutation(len(dataTrain))
        
        for i in range(0, len(dataTrain), batch_size):
            batch_idx = indices[i: i + batch_size]    
            
            old_weights = nn.getWeights().copy()
            
            activations_before, signals_before = nn.forwardPass(datapoints[batch_idx])
            original_error = insample_error(ys[batch_idx], datapoints[batch_idx], nn)
            
            gradient = nn.backProp(activations_before, signals_before, eta, ys[batch_idx])
            updated_error = insample_error(ys[batch_idx], datapoints[batch_idx], nn)
            
            if vlr:
                if updated_error < original_error:
                    eta *= alpha
                    E_ins.append(updated_error)
                else:
                    nn.setAllWeights(old_weights)
                    eta *= beta
                    E_ins.append(original_error)
            else:
                E_ins.append(original_error)
        
        val_error = insample_error(ys_val, datapoints_val, nn)
        E_vals.append(val_error)
        
        if val_error < best_val_error - min_delta:
            best_val_error = val_error
            best_weights = nn.getWeights().copy()
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        
        if epochs_without_improvement >= patience:
            print(f"\nEarly stopping at epoch {epoch}")
            print(f"Best validation error: {best_val_error:.6f} at epoch {best_epoch}")
            break

    end = time.time()
    print(f"Time taken {end-start} seconds")

    if best_weights is not None:
        nn.setAllWeights(best_weights)
        print(f"Restored best weights from epoch {best_epoch}")

    actual_epochs = epoch + 1

    num_recordings = len(E_ins)
    recording_interval = max(1, actual_epochs / num_recordings)
    epoch_numbers = np.arange(0, actual_epochs, recording_interval)[:num_recordings]

    plt.figure(figsize=(10, 6))
    plt.plot(epoch_numbers, E_ins, label='Training Error', linewidth=2)
    val_epochs = np.arange(len(E_vals))
    plt.plot(val_epochs, E_vals, label='Validation Error', linewidth=2, alpha=0.8)
    plt.axvline(x=best_epoch, color='green', linestyle='--', linewidth=2, label=f'Best Model (epoch {best_epoch})')
    plt.xlabel("Epochs", fontsize=12)
    plt.ylabel("Error", fontsize=12)
    plt.title("Training and Validation Error vs Epochs", fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("Prob2d-a_Ein_Val.png", dpi=150)
    plt.close()

    print(f"Total epochs trained: {actual_epochs}")
    print(f"Best model from epoch: {best_epoch}")
    print(f"Best validation error: {best_val_error:.6f}")

    accuracy = plotProb2(nn, dataTest, E_vals, num_epochs, "Prob2d-aBestModel")
    
    final_test_error = insample_error(ys_test, datapoints_test, nn)
    print(f"Final test error (Batch GD, best model): {final_test_error:.6f}")

    m = 10
    dims = [2, m, 1]
    nn = NeuralNet(dims, "identity", True)
    n = len(dataTrain)

    datapoints = np.zeros((n, 2))
    ys = np.zeros((n, 1))
    for idx, point in enumerate(dataTrain):
        datapoints[idx] = point[1:3]
        ys[idx] = point[-1]

    n_val = len(dataVal)
    datapoints_val = np.zeros((n_val, 2))
    ys_val = np.zeros((n_val, 1))
    for idx, point in enumerate(dataVal):
        datapoints_val[idx] = point[1:3]
        ys_val[idx] = point[-1]

    n_test = len(dataTest)
    datapoints_test = np.zeros((n_test, 2))
    ys_test = np.zeros((n_test, 1))
    for idx, point in enumerate(dataTest):
        datapoints_test[idx] = point[1:3]
        ys_test[idx] = point[-1]

    eta = 0.01
    batch_size = 1
    num_epochs = 20000000
    alpha = 1.03
    beta = 0.7
    vlr = True

    patience = 100
    min_delta = 1e-5
    best_val_error = float('inf')
    best_weights = None
    best_epoch = 0
    epochs_without_improvement = 0

    E_ins = []
    E_vals = []
    start = time.time()
    print("Starting SGD training")

    for epoch in range(num_epochs):
        if epoch % 1000 == 0:
            print(f"Starting epoch: {epoch}")
        
        indices = np.random.permutation(len(dataTrain))
        
        for i in range(0, len(dataTrain), batch_size):
            batch_idx = indices[i: i + batch_size]    
            
            old_weights = nn.getWeights().copy()
            
            activations_before, signals_before = nn.forwardPass(datapoints[batch_idx])
            original_error = insample_error(ys[batch_idx], datapoints[batch_idx], nn)
            
            gradient = nn.backProp(activations_before, signals_before, eta, ys[batch_idx])
            updated_error = insample_error(ys[batch_idx], datapoints[batch_idx], nn)
            
            if vlr:
                if updated_error < original_error:
                    eta *= alpha
                    E_ins.append(updated_error)
                else:
                    nn.setAllWeights(old_weights)
                    eta *= beta
                    E_ins.append(original_error)
            else:
                E_ins.append(original_error)
        
        val_error = insample_error(ys_val, datapoints_val, nn)
        E_vals.append(val_error)
        
        if val_error < best_val_error - min_delta:
            best_val_error = val_error
            best_weights = nn.getWeights().copy()
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        
        if epochs_without_improvement >= patience:
            print(f"\nEarly stopping at epoch {epoch}")
            print(f"Best validation error: {best_val_error:.6f} at epoch {best_epoch}")
            break

    end = time.time()
    print(f"Time taken {end-start} seconds")

    if best_weights is not None:
        nn.setAllWeights(best_weights)
        print(f"Restored best weights from epoch {best_epoch}")

    actual_epochs = epoch + 1


    num_recordings = len(E_ins)
    iteration_numbers = np.arange(num_recordings) / len(dataTrain)

    plt.figure(figsize=(10, 6))
    plt.plot(iteration_numbers, E_ins, label='Training Error', linewidth=1, alpha=0.5)
    val_epochs = np.arange(len(E_vals))
    plt.plot(val_epochs, E_vals, label='Validation Error', linewidth=2, alpha=0.8)
    plt.axvline(x=best_epoch, color='green', linestyle='--', linewidth=2, label=f'Best Model (epoch {best_epoch})')
    plt.xlabel("Epochs", fontsize=12)
    plt.ylabel("Error", fontsize=12)
    plt.title("SGD: Training and Validation Error vs Epochs", fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("Prob2d-b_SGD_Ein_Val.png", dpi=150)
    plt.close()

    print(f"Total epochs trained: {actual_epochs}")
    print(f"Best model from epoch: {best_epoch}")
    print(f"Best validation error: {best_val_error:.6f}")

    accuracy = plotProb2(nn, dataTest, E_vals, actual_epochs, "Prob2d-b_SGD_BestModel")
    final_test_error = insample_error(ys_test, datapoints_test, nn)
    print(f"Final test error (SGD, best model): {final_test_error:.6f}")
