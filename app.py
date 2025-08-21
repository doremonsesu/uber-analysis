# app.py
import os
import pandas as pd
import plotly.express as px
import streamlit as st
import folium
from streamlit_folium import st_folium
from sklearn.cluster import KMeans
from datetime import datetime

# --- Page layout & centered title ---
st.set_page_config(page_title="Uber Dashboard", layout="wide")
st.markdown("<h1 style='text-align:center'>🚖 Uber Trip Analysis Dashboard</h1>", unsafe_allow_html=True)

# --- Helpers: finalize figures + add copyright text on page bottom ---
def finalize_figure(fig, title):
    fig.update_layout(title={'text': title, 'x': 0.5}, margin=dict(b=60))
    # annotation inside figure (bottom-right)
    fig.add_annotation(
        text="©VOTANTAI_2200003284_22DTH4B",
        xref="paper", yref="paper", x=1, y=0,
        showarrow=False, font=dict(size=10), xanchor='right', yanchor='bottom'
    )
    return fig

def page_footer():
    # copyright outside the charts (bottom-right of page)
    st.markdown(
        "<div style='text-align:right; font-size:10px; color:gray; margin-top:12px'>"
        "Copyright ©VOTANTAI_2200003284_22DTH4B</div>",
        unsafe_allow_html=True
    )

# --- Load dữ liệu (cached) ---
@st.cache_data
def load_uber_data(folder_path):
    df_all = []
    if not os.path.exists(folder_path):
        return pd.DataFrame()
    for file in os.listdir(folder_path):
        if not file.lower().endswith(".csv"):
            continue
        path = os.path.join(folder_path, file)
        try:
            if file.startswith("uber-raw-data") and 'janjune' not in file:
                # đọc cột cần thiết nếu tồn tại
                tmp = pd.read_csv(path, encoding='latin1', low_memory=True)
                cols = tmp.columns.str.lower()
                # normalize column names then pick best available
                if 'date/time' in tmp.columns:
                    df = tmp[['Date/Time', 'Lat', 'Lon']].copy()
                elif 'date/time' in [c.lower() for c in tmp.columns]:
                    # fallback
                    df = tmp.loc[:, tmp.columns.str.lower().isin(['date/time','lat','lon'])]
                else:
                    df = tmp
            elif 'janjune' in file:
                tmp = pd.read_csv(path, encoding='latin1', low_memory=True)
                if 'Pickup_date' in tmp.columns:
                    df = tmp[['Pickup_date']].rename(columns={'Pickup_date': 'Date/Time'}).copy()
                    df['Lat'], df['Lon'] = None, None
                else:
                    df = tmp
            else:
                continue

            # ensure Date/Time convert
            df['Date/Time'] = pd.to_datetime(df['Date/Time'], errors='coerce')
            df.dropna(subset=['Date/Time'], inplace=True)
            # convert Lat/Lon numeric
            if 'Lat' in df.columns:
                df['Lat'] = pd.to_numeric(df['Lat'], errors='coerce')
            else:
                df['Lat'] = pd.NA
            if 'Lon' in df.columns:
                df['Lon'] = pd.to_numeric(df['Lon'], errors='coerce')
            else:
                df['Lon'] = pd.NA

            df['Company'] = 'Uber'
            df_all.append(df[['Date/Time', 'Lat', 'Lon', 'Company']])
        except Exception as e:
            st.warning(f"⚠️ Lỗi đọc {file}: {e}")

    combined = pd.concat(df_all, ignore_index=True) if df_all else pd.DataFrame(columns=['Date/Time','Lat','Lon','Company'])
    return combined

# --- Preprocess ---
def preprocess(df):
    if df.empty:
        return df
    df = df.copy()
    df['hour'] = df['Date/Time'].dt.hour
    df['weekday'] = df['Date/Time'].dt.dayofweek
    df['month'] = df['Date/Time'].dt.month
    df['date'] = df['Date/Time'].dt.date
    return df

# --- Charts (plotly) ---
def show_histogram(df, column, title, nbins=None):
    if df.empty:
        st.info("Không có dữ liệu để vẽ.")
        return
    nbins = nbins or len(df[column].dropna().unique())
    fig = px.histogram(df, x=column, nbins=nbins, color_discrete_sequence=['#636EFA'])
    fig = finalize_figure(fig, title)
    st.plotly_chart(fig, use_container_width=True)

def show_line_daily(df):
    if df.empty: 
        st.info("Không có dữ liệu để vẽ.")
        return
    daily = df.groupby('date').size().reset_index(name='Trips')
    fig = px.line(daily, x='date', y='Trips')
    fig = finalize_figure(fig, "Số chuyến theo ngày")
    st.plotly_chart(fig, use_container_width=True)

def show_heatmap(df):
    pivot = df.pivot_table(index='weekday', columns='hour', values='Date/Time', aggfunc='count').fillna(0)
    if pivot.empty:
        st.warning("⚠️ Không đủ dữ liệu để vẽ heatmap.")
        return
    fig = px.imshow(pivot, labels=dict(x="Giờ", y="Thứ", color="Số chuyến"), x=pivot.columns, y=pivot.index, color_continuous_scale='YlGnBu')
    fig = finalize_figure(fig, "Heatmap theo giờ & thứ")
    st.plotly_chart(fig, use_container_width=True)

# --- Map (folium) with sampling) ---
def plot_location_map(df, sample_size=5000):
    df_map = df.dropna(subset=['Lat','Lon']).copy()
    if df_map.empty:
        return None
    total = len(df_map)
    if total > sample_size:
        st.info(f"📍 Hiển thị ngẫu nhiên {sample_size:,} / {total:,} điểm để đảm bảo hiệu suất.")
        df_map = df_map.sample(n=sample_size, random_state=42)
    center = [df_map['Lat'].mean(), df_map['Lon'].mean()]
    m = folium.Map(location=center, zoom_start=11)
    for _, r in df_map.iterrows():
        folium.CircleMarker([r['Lat'], r['Lon']], radius=2, color='blue', fill=True).add_to(m)
    return m

# --- Clustering (KMeans) with sampling ---
def cluster_pickups(df, n_clusters=5, sample_size=5000):
    df_coords = df.dropna(subset=['Lat','Lon']).copy()
    if df_coords.empty:
        return pd.DataFrame(columns=['latitude','longitude','cluster'])
    if len(df_coords) > sample_size:
        df_coords = df_coords.sample(n=sample_size, random_state=42)
    coords = df_coords[['Lat','Lon']].astype(float)
    kmeans = KMeans(n_clusters=n_clusters, random_state=0).fit(coords)
    df_coords['cluster'] = kmeans.labels_
    df_coords = df_coords.rename(columns={'Lat':'latitude','Lon':'longitude'})
    return df_coords[['latitude','longitude','cluster']]

# --- Holiday analysis helper ---
def holiday_analysis(df):
    holidays = pd.to_datetime(["2014-07-04","2014-12-25","2015-07-04"]).date
    return df[df['date'].isin(holidays)]

# --- Sidebar UI ---
with st.sidebar:
    st.header("📁 Dữ liệu")
    folder = st.text_input("Thư mục chứa dữ liệu:", value="data")
    if st.button("🔄 Reset cache / Tải lại"):
        st.cache_data.clear()
    st.markdown("---")
    st.header("📊 Loại phân tích (chọn khi dữ liệu đã load)")

# --- Load & preprocess with spinner ---
if not os.path.exists(folder):
    st.error(f"❌ Thư mục '{folder}' không tồn tại — hãy tạo thư mục và đặt CSV vào đó.")
    st.stop()

with st.spinner("⏳ Đang nạp & xử lý dữ liệu... (có cache)"):
    df = load_uber_data(folder)
    df = preprocess(df)

cluster_available = df['Lat'].notna().sum() > 500

options = ["EDA Tổng quan","Theo giờ","Theo thứ","Theo tháng","Theo ngày","Heatmap","Bản đồ","Cao điểm","Ngày lễ"]
if cluster_available: options.append("Phân cụm vị trí")

# radio must be inside sidebar AFTER data loaded
with st.sidebar:
    page = st.radio("Chọn phân tích:", options) if options else st.info("Chưa có dữ liệu để lựa chọn.")

# --- AI insight (simple heuristic based on data) ---
def generate_insight(df, page):
    if df.empty:
        return "Không có dữ liệu."
    if page == "Theo giờ":
        top = df['hour'].value_counts().nlargest(3).index.tolist()
        return "AI: Giờ cao điểm (nhiều nhất) — " + ", ".join(f"{h}h" for h in top)
    if page == "Theo tháng":
        topm = df['month'].value_counts().nlargest(2).index.tolist()
        return f"AI: Tháng hoạt động mạnh: {', '.join(str(m) for m in topm)}"
    if page == "Ngày lễ":
        hol = holiday_analysis(df)
        if hol.empty:
            return "AI: Không có dữ liệu cho các ngày lễ đã định."
        else:
            avg_all = df.groupby('date').size().mean()
            avg_hol = hol.groupby('date').size().mean()
            cmp = "nhiều hơn" if avg_hol > avg_all else "ít hơn"
            return f"AI: Trung bình ngày lễ {cmp} ngày thường."
    if page == "Phân cụm vị trí":
        return "AI: Phân cụm cho thấy các 'hotspot' đón khách (xem bản đồ phân cụm)."
    return "AI: Không có nhận xét cụ thể."

# show AI insight in sidebar (if not EDA)
with st.sidebar:
    if options:
        if 'page' in locals() and page != "EDA Tổng quan":
            st.markdown("---")
            st.subheader("📌 Nhận xét (AI)")
            st.info(generate_insight(df, page))

# --- Main content ---
if page == "EDA Tổng quan":
    st.subheader("📊 Tổng quan dữ liệu Uber")
    st.metric("📌 Số dòng", f"{len(df):,}")
    if not df.empty:
        st.metric("📅 Khoảng thời gian", f"{df['date'].min()} → {df['date'].max()}")
    st.write("### 🧩 Thiếu dữ liệu")
    st.write(df.isnull().sum())
    st.write("### 🔍 Dữ liệu mẫu (10 dòng đầu)")
    st.dataframe(df.head(10))

elif page == "Theo giờ":
    show_histogram(df, 'hour', "Số chuyến theo giờ")

elif page == "Theo thứ":
    show_histogram(df, 'weekday', "Số chuyến theo thứ")

elif page == "Theo tháng":
    show_histogram(df, 'month', "Số chuyến theo tháng")

elif page == "Theo ngày":
    show_line_daily(df)

elif page == "Heatmap":
    show_heatmap(df)

elif page == "Bản đồ":
    m = plot_location_map(df)
    if m:
        st_folium(m, width=1000, height=600)
    else:
        st.warning("⚠️ Thiếu dữ liệu Lat/Lon để vẽ bản đồ.")

elif page == "Cao điểm":
    st.subheader("⏰ Giờ cao điểm")
    hour_df = df['hour'].value_counts().sort_index().reset_index()
    hour_df.columns = ['hour','count']
    fig = px.bar(hour_df, x='hour', y='count', labels={'hour':'Giờ','count':'Số chuyến'})
    st.plotly_chart(finalize_figure(fig, "Giờ cao điểm hoạt động"), use_container_width=True)

elif page == "Ngày lễ":
    st.subheader("🎉 Ngày lễ")
    holiday_df = holiday_analysis(df)
    if not holiday_df.empty:
        holiday_counts = holiday_df.groupby('date').size().reset_index(name='Trips')
        fig = px.bar(holiday_counts, x='date', y='Trips', labels={'date':'Ngày lễ','Trips':'Số chuyến'})
        fig.update_traces(marker_color='crimson')
        st.plotly_chart(finalize_figure(fig, "Số chuyến vào các ngày lễ"), use_container_width=True)
    else:
        st.info("Không có dữ liệu cho các ngày lễ.")

elif page == "Phân cụm vị trí":
    st.subheader("🧠 KMeans Clustering")
    clusters = st.slider("Số cụm:", 2, 10, 5)
    clustered = cluster_pickups(df, n_clusters=clusters)
    if not clustered.empty:
        st.map(clustered[['latitude','longitude']])
    else:
        st.info("Không đủ dữ liệu để phân cụm.")

# footer copyright (page bottom)
page_footer()
