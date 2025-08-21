import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")

# ----------- Tải dữ liệu Uber -----------
def load_uber_data(folder_path):
    df_all = []
    for file in os.listdir(folder_path):
        if not file.endswith(".csv"): continue
        path = os.path.join(folder_path, file)

        try:
            if file.startswith("uber-raw-data") and 'janjune' not in file:
                df = pd.read_csv(path, usecols=['Date/Time', 'Lat', 'Lon'], encoding='latin1')
                df.dropna(subset=['Date/Time'], inplace=True)
            elif 'janjune' in file:
                df = pd.read_csv(path, usecols=['Pickup_date'], encoding='latin1')
                df.rename(columns={'Pickup_date': 'Date/Time'}, inplace=True)
                df['Lat'], df['Lon'] = None, None
            else:
                continue

            df['Date/Time'] = pd.to_datetime(df['Date/Time'], errors='coerce')
            df.dropna(subset=['Date/Time'], inplace=True)
            df['Company'] = 'Uber'
            df_all.append(df)

        except Exception as e:
            print(f"⚠️ Lỗi xử lý {file}: {e}")

    return pd.concat(df_all, ignore_index=True) if df_all else pd.DataFrame()

# ----------- Tiền xử lý thời gian -----------
def preprocess(df):
    df = df[df['Date/Time'].notnull()].copy()
    df['hour'] = df['Date/Time'].dt.hour
    df['weekday'] = df['Date/Time'].dt.dayofweek
    df['month'] = df['Date/Time'].dt.month
    df['date'] = df['Date/Time'].dt.date
    return df

# ----------- Biểu đồ thống kê -----------
def plot_count(df, x, title, filename, palette='viridis'):
    plt.figure(figsize=(10, 6))
    sns.countplot(x=x, data=df, palette=palette)
    plt.title(title); plt.xlabel(x.capitalize()); plt.ylabel("Số chuyến")
    plt.tight_layout(); plt.savefig(filename); plt.close()

def plot_daily(df, title, filename):
    plt.figure(figsize=(14, 6))
    df.groupby('date').size().plot()
    plt.title(title); plt.xlabel("Ngày"); plt.ylabel("Số chuyến")
    plt.grid(True); plt.tight_layout(); plt.savefig(filename); plt.close()

def plot_heatmap(df, title, filename):
    pivot = df.pivot_table(index='weekday', columns='hour', values='Date/Time', aggfunc='count')
    if pivot.empty:
        print("⚠️ Không đủ dữ liệu heatmap."); return
    plt.figure(figsize=(12, 6))
    sns.heatmap(pivot, cmap='YlGnBu')
    plt.title(title); plt.xlabel("Giờ"); plt.ylabel("Thứ (0=Thứ Hai)")
    plt.tight_layout(); plt.savefig(filename); plt.close()

# ----------- Chạy chính -----------
if __name__ == "__main__":
    folder = "data"
    output = "charts"
    os.makedirs(output, exist_ok=True)

    print("📥 Đang nạp dữ liệu Uber...")
    df = preprocess(load_uber_data(folder))

    print("📊 Đang tạo biểu đồ...")
    plot_count(df, 'hour', "Số chuyến theo giờ", f"{output}/hourly.png")
    plot_count(df, 'weekday', "Số chuyến theo thứ", f"{output}/weekday.png", palette='Set2')
    plot_count(df, 'month', "Số chuyến theo tháng", f"{output}/monthly.png", palette='coolwarm')
    plot_daily(df, "Số chuyến theo ngày", f"{output}/daily.png")
    plot_heatmap(df, "Heatmap theo giờ và thứ", f"{output}/heatmap.png")

    print("✅ Hoàn tất! Biểu đồ đã lưu trong thư mục charts/")
