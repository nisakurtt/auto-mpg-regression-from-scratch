#Kütüphaneler
import math # metematiksel islemler 
from pathlib import Path # dosya yolu işlemleri

import matplotlib.pyplot as plt # grafik çizimi
import numpy as np # matris işlemleri
import pandas as pd # veri analizi için kullanılır


DATA_COLUMNS = [
    "mpg",
    "cylinders",
    "displacement",
    "horsepower",
    "weight",
    "acceleration",
    "model_year",
    "origin",
    "car_name",
]

ALL_FEATURE_COLUMNS = [
    "cylinders",
    "displacement",
    "horsepower",
    "weight",
    "acceleration",
    "model_year",
    "origin",
]

FEATURE_COLUMNS = [
    "displacement",
    "horsepower",
    "weight",
    "acceleration",
    "model_year",
    "origin",
]
# proje boyunca kullanılacak sabit değerler 
TARGET_COLUMN = "mpg"

TEST_RATIO = 0.20
RANDOM_SEED = 42
HIDDEN_SIZE = 24
LEARNING_RATE = 0.08
EPOCHS = 12000

# Veri yüklemek için fonksiyon
def resolve_data_path(project_root):
    candidate_paths = [
        project_root / "auto+mpg" / "auto-mpg.data",
        project_root / "data" / "auto-mpg.data",
        project_root / "auto-mpg.data",
    ]

    for candidate_path in candidate_paths:
        if candidate_path.exists():
            return candidate_path

    searched_paths = "\n".join(str(path) for path in candidate_paths)
    raise FileNotFoundError(
        "auto-mpg.data bulunamadi. Asagidaki yollarda arandi:\n"
        f"{searched_paths}"
    )

# .data dosyasını satır satır okunması
def load_auto_mpg_dataset(file_path):
    rows = []
    file_path = Path(file_path)

    for line in file_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue

        # Son alan araba adı olduğu için bosluklardan etkilenmemesi için
        # en fazla 8 kez bölme yapılıyor.
        parts = line.split(maxsplit=8)
        rows.append(parts)

    data_frame = pd.DataFrame(rows, columns=DATA_COLUMNS)
# eksik verileri NA yaptık. tüm sayısal sütunlar float yapılıyor.
    for column in DATA_COLUMNS[:-1]:
        data_frame[column] = pd.to_numeric(
            data_frame[column].replace("?", pd.NA),
            errors="coerce",
        )

    data_frame["car_name"] = data_frame["car_name"].str.strip('"')
    return data_frame


def clean_auto_mpg_dataset(data_frame):
    # Eksik horsepower değerine sahip satırlar temizleniyor
    cleaned_data_frame = data_frame.dropna(subset=["horsepower"]).reset_index(drop=True) # indeks sıfırlanıyor
    return cleaned_data_frame

# train/test ayrımı yapılıyor ve Normalizasyon işlemi.
def train_test_split(X, Y, test_ratio=TEST_RATIO, seed=RANDOM_SEED):
    sample_count = X.shape[1]
    rng = np.random.default_rng(seed)
    indices = rng.permutation(sample_count)

    test_size = int(math.ceil(sample_count * test_ratio))
    test_indices = indices[:test_size]
    train_indices = indices[test_size:]

    X_train = X[:, train_indices]
    Y_train = Y[:, train_indices]
    X_test = X[:, test_indices]
    Y_test = Y[:, test_indices]

    return X_train, Y_train, X_test, Y_test

#min - max normalizasyonu -> tüm değerleri [0,1] arasına 
def min_max_fit(X): #min max değerleri sadece eğitim verisinden 
    X_min = np.min(X, axis=1, keepdims=True)
    X_max = np.max(X, axis=1, keepdims=True)
    return X_min, X_max


def min_max_transform(X, X_min, X_max): # öğrenilen değerleri kullanarak ölçeklendiriyor
    denominator = X_max - X_min
    denominator[denominator == 0] = 1.0
    return (X - X_min) / denominator


def min_max_inverse_transform(X_scaled, X_min, X_max): #mpg ölçeğine geri çevirmek için
    return X_scaled * (X_max - X_min) + X_min

#Aktivasyon fonksiyonları ve türevleri
# türevler geri yayılımda kullanılıyor -backpropagation-
def sigmoid(Z): #gizli katmanda kullanılıyor
    return 1.0 / (1.0 + np.exp(-Z))


def sigmoid_derivative(Z):
    A = sigmoid(Z)
    return A * (1.0 - A)


def linear(Z): # çıkış katmanında kullanılıyor
    return Z


def linear_derivative(_Z):
    return 1.0

# iki katmanlı ağın ağırlıkları -w- ve biasları -b- rastgele başlıyor
def initialize_parameters(input_size, hidden_size=HIDDEN_SIZE, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)

    W1 = rng.standard_normal((hidden_size, input_size)) * 0.1
    b1 = np.zeros((hidden_size, 1))
    W2 = rng.standard_normal((1, hidden_size)) * 0.1
    b2 = np.zeros((1, 1))

    return W1, b1, W2, b2

# ileri yayılım -> girdi katmanından çıktı katmanına doğru hesaplanır ve loss bulunur.
# loss olarak ortalama karesel hata -mse- kullanılıyor
# / 2 ise türevi kolaylaştırmak için
def forward(X, Y, W1, b1, W2, b2):
    m = X.shape[1]

    # 1. katman ileri yayılım
    Z1 = W1 @ X + b1
    A1 = sigmoid(Z1)

    # 2. katman ileri yayılım
    Z2 = W2 @ A1 + b2
    A2 = linear(Z2)
    Y_hat = A2

    E = Y_hat - Y
    L = (E @ E.T) / (2 * m)
    loss = L[0, 0]

    cache = (Z1, A1, Z2, A2)
    return Y_hat, loss, cache

# geri yayılım -> zincir kuralıyla fonksiyonunun her ağırlığa göre türevi alınır.
#çıkış katmanından başlayarak gizli katmana doğru hesaplanır.
def backward(X, Y, W2, cache):
    m = X.shape[1]
    Z1, A1, Z2, A2 = cache

    # Çıkış katmanı geri yayılım
    dA2 = A2 - Y
    dZ2 = dA2 * linear_derivative(Z2)
    dW2 = (dZ2 @ A1.T) / m
    db2 = np.sum(dZ2, axis=1, keepdims=True) / m

    # Gizli katman geri yayılım
    dA1 = W2.T @ dZ2
    dZ1 = dA1 * sigmoid_derivative(Z1)
    dW1 = (dZ1 @ X.T) / m
    db1 = np.sum(dZ1, axis=1, keepdims=True) / m

    return dW1, db1, dW2, db2

#hesaplanan gradyanlar ağırlıkları ve sabitleri günceller.
#alpha öğrenme oranıdır ne kadar büyük adımlar atacağımızı belirler.
def gradient_descent(W1, b1, W2, b2, dW1, db1, dW2, db2, alpha):
    W1 = W1 - alpha * dW1
    b1 = b1 - alpha * db1
    W2 = W2 - alpha * dW2
    b2 = b2 - alpha * db2
    return W1, b1, W2, b2

# eğitim döngüsü -> ileri yayılım, geri yayılım ve ağırlık güncelleme 
# her 500 epoch'ta kayıp değeri yazdırır
def train_model(X_train, Y_train, hidden_size=HIDDEN_SIZE, alpha=LEARNING_RATE, epochs=EPOCHS, seed=RANDOM_SEED):
    input_size = X_train.shape[0]
    W1, b1, W2, b2 = initialize_parameters(input_size, hidden_size, seed=seed)

    loss_history = []

    for epoch in range(epochs):
        Y_hat, loss, cache = forward(X_train, Y_train, W1, b1, W2, b2)
        dW1, db1, dW2, db2 = backward(X_train, Y_train, W2, cache)
        W1, b1, W2, b2 = gradient_descent(
            W1, b1, W2, b2, dW1, db1, dW2, db2, alpha
        )

        loss_history.append(loss)

        if epoch % 500 == 0:
            print(f"Epoch {epoch:5d} - Egitim Kaybi (L): {loss:.6f}")

    return (W1, b1, W2, b2), loss_history


def predict(X, parameters):
    W1, b1, W2, b2 = parameters
    Y_hat, _, _ = forward(X, np.zeros((1, X.shape[1])), W1, b1, W2, b2)
    return Y_hat
#metrik fonksiyonları -> modelin performansını değerlendirmek için 

def mean_squared_error(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


def root_mean_squared_error(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def mean_absolute_error(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))


def r2_score(y_true, y_pred):
    y_mean = np.mean(y_true)
    ss_total = np.sum((y_true - y_mean) ** 2)
    ss_residual = np.sum((y_true - y_pred) ** 2)
    return 1.0 - (ss_residual / ss_total)


def evaluate_regression(y_true, y_pred):
    return {
        "MSE": mean_squared_error(y_true, y_pred),
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }

#grafik fonksiyonları
# her grafik png olarak outputs klasörüne kaydedilir

# loss curve -> eğitim sürecindeki kayıp değerlerini gösterir
def save_loss_curve(loss_history, output_path):
    plt.figure(figsize=(8, 5))
    plt.plot(loss_history, color="darkred", linewidth=2)
    plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (L)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

# actual vs predicted -> gerçek mpg değerleri ile modelin tahmin ettiği mpg değerlerini karşılaştırır
def save_actual_vs_predicted(y_true, y_pred, output_path):
    plt.figure(figsize=(7, 7))
    plt.scatter(y_true, y_pred, color="steelblue", alpha=0.8)

    min_value = min(np.min(y_true), np.min(y_pred))
    max_value = max(np.max(y_true), np.max(y_pred))
    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        color="darkorange",
        linewidth=2,
    )

    plt.title("Actual vs. Predicted MPG")
    plt.xlabel("Actual MPG")
    plt.ylabel("Predicted MPG")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

# residual plot -> tahmin hatalarını görselleştirir. Tahmin edilen değerler ile gerçek değerler arasındaki farkları gösterir.
def save_residual_plot(y_true, y_pred, output_path):
    residuals = y_true - y_pred

    plt.figure(figsize=(8, 5))
    plt.scatter(y_pred, residuals, color="teal", alpha=0.8)
    plt.axhline(0.0, color="darkred", linewidth=2)
    plt.title("Residual Plot")
    plt.xlabel("Predicted MPG")
    plt.ylabel("Residual (Actual - Predicted)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

# correlation heatmap -> tüm sayısal özellikler arasındaki korelasyonları gösterir. Özellikle hedef değişkenle olan korelasyonlara odaklanır.
def save_correlation_heatmap(data_frame, output_path):
    correlation_frame = data_frame[ALL_FEATURE_COLUMNS + [TARGET_COLUMN]].corr(
        numeric_only=True
    )
    correlation_matrix = correlation_frame.to_numpy()

    plt.figure(figsize=(8, 6))
    image = plt.imshow(correlation_matrix, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    plt.colorbar(image, fraction=0.046, pad=0.04)

    axis_labels = correlation_frame.columns.tolist()
    axis_positions = np.arange(len(axis_labels))
    plt.xticks(axis_positions, axis_labels, rotation=45, ha="right")
    plt.yticks(axis_positions, axis_labels)
    plt.title("Correlation Matrix")

    for row_index in range(correlation_matrix.shape[0]):
        for column_index in range(correlation_matrix.shape[1]):
            plt.text(
                column_index,
                row_index,
                f"{correlation_matrix[row_index, column_index]:.2f}",
                ha="center",
                va="center",
                color="black",
                fontsize=8,
            )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

# numpy matrislerine dönüştürme -> modelin eğitiminde kullanılacak matris formatına çevirir
def prepare_numpy_matrices(data_frame):
    X = data_frame[FEATURE_COLUMNS].to_numpy(dtype=float).T
    Y = data_frame[[TARGET_COLUMN]].to_numpy(dtype=float).T
    return X, Y

# Özellik özetini oluşturma
def create_feature_summary(data_frame):
    correlation_series = (
        data_frame[ALL_FEATURE_COLUMNS + [TARGET_COLUMN]]
        .corr(numeric_only=True)[TARGET_COLUMN]
        .sort_values(ascending=False)
    )

    summary_lines = []
    summary_lines.append("=== Dataset Summary ===")
    summary_lines.append(f"Number of samples: {data_frame.shape[0]}")
    summary_lines.append(f"Target: {TARGET_COLUMN}")
    summary_lines.append("Features: " + ", ".join(FEATURE_COLUMNS))
    summary_lines.append("")
    summary_lines.append("=== Correlations with MPG ===")
    summary_lines.append(correlation_series.to_string())
    summary_lines.append("")
    summary_lines.append("=== Origin Distribution ===")
    summary_lines.append(data_frame["origin"].value_counts().sort_index().to_string())
    summary_lines.append("")
    summary_lines.append("=== Cylinder Distribution ===")
    summary_lines.append(data_frame["cylinders"].value_counts().sort_index().to_string())

    return "\n".join(summary_lines)

# Performans metriklerini ve diğer önemli bilgileri içeren bir özet raporu oluşturur. Bu rapor, eğitim ve test performansını, kullanılan hiperparametreleri ve veri seti hakkında temel bilgileri içerir.
def create_metrics_summary(
    train_metrics,
    test_metrics,
    cleaned_data_frame,
    loss_history,
    data_path,
):
    summary_lines = []
    summary_lines.append("=== Regression Results ===")
    summary_lines.append(f"Dataset file: {data_path.name}")
    summary_lines.append(f"Number of samples: {cleaned_data_frame.shape[0]}")
    summary_lines.append(f"Target: {TARGET_COLUMN}")
    summary_lines.append("Features: " + ", ".join(FEATURE_COLUMNS))
    summary_lines.append("")
    summary_lines.append("=== Hyperparameters ===")
    summary_lines.append(f"Test ratio: {TEST_RATIO}")
    summary_lines.append(f"Hidden units: {HIDDEN_SIZE}")
    summary_lines.append(f"Learning rate (alpha): {LEARNING_RATE}")
    summary_lines.append(f"Epochs: {EPOCHS}")
    summary_lines.append(f"Random seed: {RANDOM_SEED}")
    summary_lines.append(f"Final training loss (L): {loss_history[-1]:.6f}")
    summary_lines.append("")
    summary_lines.append("=== Training Performance ===")
    for metric_name, metric_value in train_metrics.items():
        summary_lines.append(f"{metric_name}: {metric_value:.6f}")
    summary_lines.append("")
    summary_lines.append("=== Test Performance ===")
    for metric_name, metric_value in test_metrics.items():
        summary_lines.append(f"{metric_name}: {metric_value:.6f}")

    return "\n".join(summary_lines)

# Veri seti özetini yazdırma
def print_dataset_summary(raw_data_frame, cleaned_data_frame):
    print("=== Veri Seti Ozeti ===")
    print(f"Ham veri boyutu             : {raw_data_frame.shape}")
    print(f"Temizlenmis veri boyutu     : {cleaned_data_frame.shape}")
    print(
        f"Silinen eksik satir sayisi  : "
        f"{raw_data_frame.shape[0] - cleaned_data_frame.shape[0]}"
    )
    print(f"Kullanilan ozellik sayisi   : {len(FEATURE_COLUMNS)}")
    print(f"Hedef degisken              : {TARGET_COLUMN}")
    print("\n=== Eksik Deger Sayilari ===")
    print(raw_data_frame.isna().sum().to_string())
    print("\n=== Sayisal Ozet ===")
    print(
        cleaned_data_frame[FEATURE_COLUMNS + [TARGET_COLUMN]]
        .describe()
        .round(3)
        .to_string()
    )

# Ana fonksiyon -> tüm adımları sırayla çalıştırır. Veri yükleme, temizleme, eğitim/test ayrımı, model eğitimi, tahmin ve değerlendirme işlemlerini gerçekleştirir. Ayrıca grafiklerin ve özet raporların oluşturulmasını sağlar.
def main():
    project_root = Path(__file__).resolve().parent
    data_path = resolve_data_path(project_root)
    output_dir = project_root / "outputs"
    output_dir.mkdir(exist_ok=True)

    raw_data_frame = load_auto_mpg_dataset(data_path)
    cleaned_data_frame = clean_auto_mpg_dataset(raw_data_frame)

    print_dataset_summary(raw_data_frame, cleaned_data_frame)

    feature_summary = create_feature_summary(cleaned_data_frame)
    print("\n" + feature_summary)

    X_raw, Y_raw = prepare_numpy_matrices(cleaned_data_frame)

    X_train_raw, Y_train_raw, X_test_raw, Y_test_raw = train_test_split(
        X_raw,
        Y_raw,
        test_ratio=TEST_RATIO,
        seed=RANDOM_SEED,
    )

    X_min, X_max = min_max_fit(X_train_raw)
    Y_min, Y_max = min_max_fit(Y_train_raw)

    X_train = min_max_transform(X_train_raw, X_min, X_max)
    X_test = min_max_transform(X_test_raw, X_min, X_max)
    Y_train = min_max_transform(Y_train_raw, Y_min, Y_max)

    print("\n=== Egitim/Test Dagilimi ===")
    print(f"Egitim ornek sayisi : {X_train.shape[1]}")
    print(f"Test ornek sayisi   : {X_test.shape[1]}")
    print(f"X_train boyutu      : {X_train.shape}")
    print(f"Y_train boyutu      : {Y_train.shape}")

    parameters, loss_history = train_model(
        X_train,
        Y_train,
        hidden_size=HIDDEN_SIZE,
        alpha=LEARNING_RATE,
        epochs=EPOCHS,
        seed=RANDOM_SEED,
    )

    Y_train_hat_scaled = predict(X_train, parameters)
    Y_test_hat_scaled = predict(X_test, parameters)

    Y_train_hat = min_max_inverse_transform(Y_train_hat_scaled, Y_min, Y_max)
    Y_test_hat = min_max_inverse_transform(Y_test_hat_scaled, Y_min, Y_max)

    train_metrics = evaluate_regression(Y_train_raw, Y_train_hat)
    test_metrics = evaluate_regression(Y_test_raw, Y_test_hat)

    print("\n=== Training Performance ===")
    for metric_name, metric_value in train_metrics.items():
        print(f"{metric_name:>5s} : {metric_value:.6f}")

    print("\n=== Test Performance ===")
    for metric_name, metric_value in test_metrics.items():
        print(f"{metric_name:>5s} : {metric_value:.6f}")

    prediction_frame = pd.DataFrame(
        {
            "actual_mpg": Y_test_raw.flatten(),
            "predicted_mpg": Y_test_hat.flatten(),
        }
    )
    prediction_frame.to_csv(output_dir / "test_predictions.csv", index=False)

    feature_summary_path = output_dir / "feature_summary.txt"
    feature_summary_path.write_text(feature_summary, encoding="utf-8")

    metrics_summary = create_metrics_summary(
        train_metrics,
        test_metrics,
        cleaned_data_frame,
        loss_history,
        data_path,
    )
    metrics_summary_path = output_dir / "metrics_summary.txt"
    metrics_summary_path.write_text(metrics_summary, encoding="utf-8")

    save_loss_curve(loss_history, output_dir / "loss_curve.png")
    save_actual_vs_predicted(
        Y_test_raw.flatten(),
        Y_test_hat.flatten(),
        output_dir / "actual_vs_predicted.png",
    )
    save_residual_plot(
        Y_test_raw.flatten(),
        Y_test_hat.flatten(),
        output_dir / "residual_plot.png",
    )
    save_correlation_heatmap(
        cleaned_data_frame,
        output_dir / "correlation_heatmap.png",
    )

    print("\n=== Olusturulan Dosyalar ===")
    print(output_dir / "loss_curve.png")
    print(output_dir / "actual_vs_predicted.png")
    print(output_dir / "residual_plot.png")
    print(output_dir / "correlation_heatmap.png")
    print(output_dir / "test_predictions.csv")
    print(feature_summary_path)
    print(metrics_summary_path)


if __name__ == "__main__":
    main()