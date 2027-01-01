import re, warnings
import numpy as np, pandas as pd, streamlit as st, plotly.express as px
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX
warnings.filterwarnings('ignore')

st.set_page_config(page_title='Demand Forecasting Dashboard', page_icon='📦', layout='wide')
st.markdown('<style>[data-testid="stMetric"]{background:#EFE7D5;border:1px solid #D8CBB0;'
            'border-radius:10px;padding:16px}</style>', unsafe_allow_html=True)
px.defaults.color_discrete_sequence = ['#3E3124','#8A6F4E','#B89F7A','#6F7360','#C9B99B']
MODELS = ['Baseline','Linear Regression','Random Forest','SARIMAX']
NONE = '(none)'
NAMES = {'Date': ['date','weekstarting','orderdate','invoicedate','transactiondate','week','month','day','period'],
         'Quantity': ['quantity','unitssold','qty','units','demand','salesqty','sales','revenue','amount'],
         'Product': ['brand','product','item','sku','productname','category','stockcode','description'],
         'Location': ['store','shop','branch','outlet','location','region','city','warehouse'],
         'Price': ['price','unitprice','sellingprice','mrp','rate'],
         'Promotion': ['advert','promotion','promo','discount','offer','campaign','feat']}

def detect(columns):
    clean = {c: re.sub('[^a-z0-9]', '', str(c).lower()) for c in columns}
    found, used = {}, set()
    for exact in (True, False):
        for role, names in NAMES.items():
            for n in names:
                hit = next((c for c, k in clean.items() if c not in used and (k == n if exact else n in k)), None)
                if role not in found and hit is not None:
                    found[role] = hit; used.add(hit)
    return found

def number(s):
    return pd.to_numeric(s.astype(str).str.replace(r'[^0-9.\-]', '', regex=True), errors='coerce')

@st.cache_data
def prepare(raw, cols, freq, dayfirst, zero_fill, limit):
    d = pd.DataFrame(index=raw.index)
    d['Date'] = pd.to_datetime(raw[cols['Date']].astype(str), errors='coerce', format='mixed', dayfirst=dayfirst)
    d['Quantity'] = number(raw[cols['Quantity']])
    for role in ['Product','Location']:
        d[role] = raw[cols[role]].astype(str) if cols[role] != NONE else 'All'
    d['Price'] = number(raw[cols['Price']]) if cols['Price'] != NONE else 1.0
    d.loc[d.Price <= 0, 'Price'] = np.nan
    d['Promotion'] = 0
    if cols['Promotion'] != NONE:
        p = raw[cols['Promotion']]
        yes = p.astype(str).str.strip().str.lower().isin(['yes','y','true'])
        d['Promotion'] = (yes | (number(p) > 0)).astype(int)
    d = d.dropna(subset=['Date','Quantity'])
    d = d[d.Quantity >= 0]
    if d.empty:
        return d
    start = d.Date.min().normalize()
    if freq == 'Weekly':
        d['Date'] = start + pd.to_timedelta((d.Date - start).dt.days // 7 * 7, unit='D')
    elif freq == 'Monthly':
        d['Date'] = d.Date.dt.to_period('M').dt.to_timestamp()
    else:
        d['Date'] = d.Date.dt.normalize()
    keys = ['Location','Product']
    top = d.groupby(keys).Quantity.sum().nlargest(limit).index
    d = d[d.set_index(keys).index.isin(top)]
    g = d.groupby(keys + ['Date']).agg(Quantity=('Quantity','sum'), Price=('Price','mean'), Promotion=('Promotion','max'))
    dates = pd.date_range(d.Date.min(), d.Date.max(), freq={'Daily':'D','Weekly':'7D','Monthly':'MS'}[freq])
    idx = pd.MultiIndex.from_tuples([(a, b, t) for a, b in top for t in dates], names=keys + ['Date'])
    f = g.reindex(idx).reset_index()
    if zero_fill:
        f['Quantity'] = f.Quantity.fillna(0)
    f['Price'] = f.groupby(keys).Price.transform(lambda s: s.ffill().bfill()).fillna(1.0)
    f['Promotion'] = f.Promotion.fillna(0)
    return f

def features(f):
    X = pd.DataFrame({'LogPrice': np.log(f.Price), 'Promotion': f.Promotion,
                      'Location': f.Location, 'Product': f['Product'], 'Month': f.Date.dt.month,
                      'Weekday': f.Date.dt.dayofweek}, index=f.index)
    if 1 < f['Product'].nunique() <= 10:
        comp = f.pivot_table(index=['Location','Date'], columns='Product', values='Price')
        comp = comp.groupby(level=0).ffill().bfill().add_prefix('Price_')
        X = X.join(f[['Location','Date']].join(comp, on=['Location','Date'])[list(comp.columns)])
        X = X.fillna({c: f.Price.median() for c in comp.columns})
        for b in f['Product'].unique():
            X['LogPrice_' + b] = X.LogPrice * (f['Product'] == b)
    return pd.get_dummies(X, columns=['Location','Product','Month','Weekday'], dtype=float)

@st.cache_resource(show_spinner=False, max_entries=20)
def fit(f, cut, name):
    """Train on data up to cut; return a function that predicts the rows which follow."""
    train = (f.Date <= cut) & f.Quantity.notna()
    y = np.log(f.Quantity.clip(lower=1))
    keys = ['Location','Product']
    avg = f[train].groupby(keys).Quantity.mean()
    if name == 'Baseline':
        return lambda fut: np.array([avg.get((a, b), f[train].Quantity.mean()) for a, b in zip(fut.Location, fut['Product'])])
    if name in ('Linear Regression','Random Forest'):
        X = features(f)
        model = LinearRegression() if name == 'Linear Regression' else RandomForestRegressor(
            n_estimators=300 if len(f) < 20000 else 80, min_samples_leaf=3, random_state=42)
        model.fit(X[train], y[train])
        def predict(fut):
            both = pd.concat([f[f.Date <= cut], fut], ignore_index=True)
            Z = features(both).reindex(columns=X.columns, fill_value=0).tail(len(fut))
            return np.exp(model.predict(Z))
        return predict
    fitted = {}
    def predict(fut):
        out = pd.Series(index=fut.index, dtype=float)
        for key, rows in fut.groupby(keys):
            if key not in fitted:
                s = f[(f.Location == key[0]) & (f['Product'] == key[1]) & (f.Date <= cut)]
                x = pd.DataFrame({'LogPrice': np.log(s.Price), 'Promotion': s.Promotion})
                use = [c for c in x if x[c].nunique() > 1]
                try:
                    m = SARIMAX(y[s.index].where(s.Quantity.notna()).values, exog=x[use].values if use else None,
                                order=(1,0,0), trend='c').fit(disp=False)
                except Exception:
                    m = None
                fitted[key] = (m, use)
            m, use = fitted[key]
            z = pd.DataFrame({'LogPrice': np.log(rows.Price), 'Promotion': rows.Promotion})
            if m is None:
                out[rows.index] = avg.get(key, f[train].Quantity.mean())
            else:
                out[rows.index] = np.exp(m.forecast(len(rows), exog=z[use].values if use else None))
        return out.values
    return predict

@st.cache_data(show_spinner='Training and comparing four models...')
def evaluate(f, h):
    dates = np.sort(f.Date.unique())
    results = []
    for end in (len(dates) - h - 1, len(dates) - 2*h - 1):
        cut = pd.Timestamp(dates[end])
        rows = f[(f.Date > cut) & (f.Date <= pd.Timestamp(dates[end + h]))]
        res = rows.copy()
        for n in MODELS:
            res[n] = fit(f, cut, n)(rows)
        results.append(res.dropna(subset=['Quantity']))
    return results

def errors(res):
    q = res.Quantity
    total = max(q.sum(), 1)
    return pd.DataFrame({n: {'MAE': (q - res[n]).abs().mean(), 'RMSE': np.sqrt(((q - res[n])**2).mean()),
                             'WAPE %': (q - res[n]).abs().sum() / total * 100,
                             'Bias %': (res[n].sum() / total - 1) * 100} for n in MODELS}).T.round(1)

def show(fig):
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=0, r=0, t=50, b=0))
    st.plotly_chart(fig)

with st.sidebar:
    st.header('📦 Demand planner')
    source = st.radio('Data', ['Sample (orange juice)', 'Upload my CSV'])
    uploaded = st.file_uploader('Sales CSV', type=['csv']) if source == 'Upload my CSV' else None

st.title('Sales Prediction and Demand Forecasting')
if source == 'Upload my CSV' and uploaded is None:
    st.info('Upload a CSV from the sidebar. It needs a date column and a sales quantity (or value) column. '
            'Product, store, price and promotion columns are optional.')
    st.stop()
try:
    raw = pd.read_csv(uploaded if uploaded else 'orange_juice_sales.csv', sep=None, engine='python',
                      encoding_errors='replace')
except Exception as e:
    st.error(f'Could not read the file: {e}'); st.stop()

guess, tag = detect(raw.columns), uploaded.name if uploaded else 'sample'
with st.sidebar:
    st.subheader('Columns (auto-detected)')
    cols = {}
    for role in NAMES:
        options = [NONE] + list(raw.columns)
        cols[role] = st.selectbox(role, options, options.index(guess[role]) if role in guess else 0, key=f'{role}{tag}')
if NONE in (cols['Date'], cols['Quantity']):
    st.warning('Choose the Date and Quantity columns in the sidebar.'); st.stop()

text = raw[cols['Date']].astype(str)
first = pd.to_numeric(text.str.extract(r'^(\d{1,2})[-/.]')[0], errors='coerce')
with st.sidebar:
    dayfirst = st.checkbox('Dates are day-first (DD/MM)', bool(first.max() > 12), key=f'df{tag}')
parsed = pd.to_datetime(text, errors='coerce', format='mixed', dayfirst=dayfirst).dropna()
if parsed.empty:
    st.error('The Date column could not be read as dates. Pick another column.'); st.stop()
gap = pd.Series(parsed.dt.normalize().unique()).sort_values().diff().dt.days.median()
levels = ['Daily','Weekly','Monthly']
low = 0 if gap <= 2 else 1 if gap <= 10 else 2
with st.sidebar:
    st.subheader('Settings')
    freq = st.selectbox('Forecast by', levels[low:], key=f'fq{tag}')
    zero_fill = st.checkbox('Periods with no rows mean zero sales', False, key=f'z{tag}')
    limit = st.slider('Largest product-store series to model', 1, 50, 30)

f = prepare(raw, cols, freq, dayfirst, zero_fill, limit)
n = f.Date.nunique() if len(f) else 0
if n < 24:
    st.error(f'Only {n} {freq.lower()} periods found; at least 24 are needed. Try a finer "Forecast by" or more history.')
    st.stop()
top_h = min(26, n // 4)
with st.sidebar:
    h = st.slider('Test period length', 4, top_h, min(12, top_h), key=f'h{tag}{freq}')

has_price, has_promo = cols['Price'] != NONE, cols['Promotion'] != NONE
test, val = evaluate(f, h)
if test.empty or val.empty:
    st.error('No sales fall in the test periods. Tick "zero sales" or change the settings.'); st.stop()
scores, val_scores = errors(test), errors(val)
best = val_scores['WAPE %'].idxmin()

def multiplier(level):
    return max((val.Quantity / val[best]).quantile(level / 100), 0)

with st.expander('📄 File preview and detected setup'):
    st.dataframe(raw.head(10))
    st.caption(f'{len(raw):,} rows × {raw.shape[1]} columns')
    st.write({**cols, 'Forecast by': freq})
st.info(f'**{freq} forecast** · {f.groupby(["Location","Product"]).ngroups} series · best model: **{best}**'
        + ('' if has_price else ' · no price column') + ('' if has_promo else ' · no promotion column'))

t_plan, t_data, t_model, t_action, t_about = st.tabs(
    ['Forecast and stock', 'Data exploration', 'Model accuracy', 'Recommendations', 'Project overview'])

with t_plan:
    a, b, c = st.columns(3)
    location = a.selectbox('Store / location', sorted(f.Location.unique()))
    product = b.selectbox('Product', sorted(f[f.Location == location]['Product'].unique()))
    ahead = c.slider('Periods ahead', 1, h, 1)
    s = f[(f.Location == location) & (f['Product'] == product)]
    key = f'{tag}{location}{product}'
    price, promo = float(s.Price.iloc[-1]), 0
    a, b = st.columns(2)
    if has_price:
        price = a.number_input('Planned price', min_value=0.01, value=max(round(price, 2), 0.01), key='p' + key)
        if not s.Price.min() <= price <= s.Price.max():
            st.warning('This price is outside the historical range, so the forecast is less reliable.')
    if has_promo:
        promo = int(b.toggle('Promotion running', key='a' + key))
    level = st.select_slider('Stock buffer level (%)', [70, 80, 85, 90, 95], 85)
    step = {'Daily': pd.DateOffset(days=1), 'Weekly': pd.DateOffset(weeks=1), 'Monthly': pd.DateOffset(months=1)}[freq]
    future = pd.DataFrame({'Location': location, 'Product': product, 'Price': price, 'Promotion': promo,
                           'Date': [f.Date.max() + step * i for i in range(1, ahead + 1)]})
    with st.spinner('Forecasting...'):
        model = fit(f, f.Date.max(), best)
        future['Forecast'] = np.round(model(future))
    future['Stock to hold'] = np.ceil(future.Forecast * multiplier(level))
    a, b, c = st.columns(3)
    a.metric('Forecast, total', f'{future.Forecast.sum():,.0f}')
    b.metric('Stock, total', f'{future["Stock to hold"].sum():,.0f}')
    c.metric('Expected revenue' if has_price else 'Buffer multiplier',
             f'{(future.Forecast * price).sum():,.0f}' if has_price else f'{multiplier(level):.2f}')
    line = pd.concat([s[['Date','Quantity']].rename(columns={'Quantity':'Value'}).assign(Series='Actual'),
                      future[['Date','Forecast']].rename(columns={'Forecast':'Value'}).assign(Series='Forecast')])
    show(px.line(line, x='Date', y='Value', color='Series', markers=True, title='History and forecast'))
    table = future[['Date','Forecast','Stock to hold']]
    st.dataframe(table, hide_index=True)
    st.download_button('Download this forecast', table.to_csv(index=False), 'forecast.csv', 'text/csv')
    if has_price and st.button('Show price what-if'):
        grid = np.linspace(s.Price.min(), s.Price.max(), 15)
        with st.spinner('Testing prices...'):
            units = [model(future.head(1).assign(Price=p))[0] for p in grid]
        show(px.line(x=grid, y=units, labels={'x':'Price','y':'Forecast'}, title='Next period forecast by price'))

with t_data:
    a, b, c = st.columns(3)
    a.metric('Rows in file', f'{len(raw):,}')
    b.metric('Periods', n)
    c.metric('Empty series-periods', int(f.Quantity.isna().sum()))
    seen = f.dropna(subset=['Quantity'])
    nums = ['Quantity'] + (['Price'] if has_price else []) + (['Promotion'] if has_promo else [])
    st.subheader('Descriptive statistics')
    st.dataframe(seen[nums].describe().T.round(2))
    if len(nums) > 1:
        show(px.imshow(seen[nums].corr().round(2), text_auto=True, zmin=-1, zmax=1, title='Correlation',
                       color_continuous_scale=['#8A6F4E','#F8F3E8','#3E3124']))
    view = st.radio('Compare by', ['Product','Location'], horizontal=True)
    show(px.line(seen.groupby(['Date', view], as_index=False).Quantity.sum(), x='Date', y='Quantity', color=view,
                 title=f'Sales by {view.lower()}'))
    show(px.bar(seen.assign(Month=seen.Date.dt.month).groupby('Month', as_index=False).Quantity.mean(),
                x='Month', y='Quantity', title='Average sales by month'))

with t_model:
    st.subheader('Validation (used to choose the model)'); st.dataframe(val_scores)
    st.subheader('Test (final check)'); st.dataframe(scores)
    picked = st.multiselect('Models to plot', MODELS, MODELS)
    show(px.line(test.groupby('Date')[['Quantity'] + picked].sum().reset_index(), x='Date',
                 y=['Quantity'] + picked, title='Test period: actual vs forecast'))

with t_action:
    stock = np.ceil(test[best] * multiplier(level))
    covered = (stock >= test.Quantity).mean() * 100
    st.markdown(f'1. Use **{best}** for ordering. Its test WAPE is {scores.loc[best,"WAPE %"]}% '
                f'(baseline {scores.loc["Baseline","WAPE %"]}%).\n'
                f'2. At buffer level {level}, stock covered {covered:.0f}% of test periods.\n'
                '3. Raise the buffer only where a lost sale costs more than leftover stock.\n'
                '4. Review forecasts each period and retrain with new sales.')
    if has_promo and seen.Promotion.nunique() > 1 and seen[seen.Promotion == 0].Quantity.median() > 0:
        lift = seen.groupby('Promotion').Quantity.median()
        st.write(f'Median sales in promotion periods were {lift[1] / lift[0]:.1f} times those of other periods. '
                 'This is an association, not proof of cause.')
    plan = test[['Location','Product','Date','Quantity']].assign(Forecast=test[best].round(), Stock=stock)
    st.download_button('Download test-period stock plan', plan.to_csv(index=False), 'stock_plan.csv', 'text/csv')

with t_about:
    st.markdown('**Problem:** order enough stock to meet demand without tying up money in leftovers.\n\n'
                '**Objectives:** forecast demand, see what drives it, and set stock levels.\n\n'
                '**Method:** clean data, compare four models, choose on a validation period, check on a later test period.\n\n'
                '**Limitations:** no cost, holiday or current stock data; future prices and promotions are assumed known.')
    if source != 'Upload my CSV':
        st.markdown("**Data source:** Dominick's Finer Foods orange juice scanner data "
                    '(James M. Kilts Center, University of Chicago Booth).')
