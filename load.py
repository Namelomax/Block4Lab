import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import matplotlib.gridspec as gridspec
from datetime import datetime
import requests

# ============================================================
# ЗАГРУЗКА ДАННЫХ
# ============================================================
def get_binance_data(symbol='BTCUSDT', interval='1d', limit=500):
    url = 'https://api.binance.com/api/v3/klines'
    params = {'symbol': symbol, 'interval': interval, 'limit': limit}
    response = requests.get(url, params=params)
    data = response.json()

    df = pd.DataFrame(data, columns=[
        'timestamp', 'open', 'high', 'low', 'close', 'volume',
        'close_time', 'quote_volume', 'trades', 'taker_buy_base',
        'taker_buy_quote', 'ignore'
    ])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df = df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]
    for col in ['open', 'high', 'low', 'close', 'volume']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    return df

# ============================================================
# ИНДИКАТОРЫ
# ============================================================
def calculate_sma(data, period):
    return data.rolling(window=period).mean()

# ============================================================
# СИГНАЛЫ
# ============================================================
def generate_signals(df):
    df['signal'] = 0
    for i in range(1, len(df)):
        # Golden Cross — покупка
        if (df['SMA_10'].iloc[i]   > df['SMA_30'].iloc[i] and
                df['SMA_10'].iloc[i-1] <= df['SMA_30'].iloc[i-1]):
            df.loc[df.index[i], 'signal'] = 1
        # Death Cross — продажа
        elif (df['SMA_10'].iloc[i]   < df['SMA_30'].iloc[i] and
              df['SMA_10'].iloc[i-1] >= df['SMA_30'].iloc[i-1]):
            df.loc[df.index[i], 'signal'] = -1
    return df

# ============================================================
# СИМУЛЯТОР
# ============================================================
class TradingSimulator:
    def __init__(self, initial_balance=10000, commission=0.001):
        self.initial_balance = initial_balance
        self.balance         = initial_balance
        self.commission      = commission
        self.position        = 0
        self.position_price  = 0
        self.trades          = []
        self.in_position     = False

    def buy(self, price, timestamp):
        if not self.in_position:
            self.position       = (self.balance * (1 - self.commission)) / price
            self.position_price = price
            self.balance        = 0
            self.in_position    = True
            self.trades.append({
                'timestamp': timestamp, 'type': 'BUY',
                'price': price, 'amount': self.position,
                'balance': self.balance
            })
            print(f"[BUY]  {timestamp}: Куплено {self.position:.6f} BTC по {price:.2f} USDT")

    def sell(self, price, timestamp):
        if self.in_position:
            self.balance = self.position * price * (1 - self.commission)
            profit         = self.balance - self.initial_balance
            profit_percent = (profit / self.initial_balance) * 100
            self.trades.append({
                'timestamp': timestamp, 'type': 'SELL',
                'price': price, 'amount': self.position,
                'balance': self.balance,
                'profit': profit, 'profit_percent': profit_percent
            })
            print(f"[SELL] {timestamp}: Продано {self.position:.6f} BTC по {price:.2f} USDT")
            print(f"       Прибыль: {profit:.2f} USDT ({profit_percent:.2f}%)")
            self.position       = 0
            self.position_price = 0
            self.in_position    = False

    def run_backtest(self, df):
        for i in range(len(df)):
            row = df.iloc[i]
            if row['signal'] == 1:
                self.buy(row['close'], row['timestamp'])
            elif row['signal'] == -1:
                self.sell(row['close'], row['timestamp'])
        if self.in_position:
            last = df.iloc[-1]
            self.sell(last['close'], last['timestamp'])
        return self.get_statistics()

    def get_statistics(self):
        trades_df = pd.DataFrame(self.trades)
        if len(trades_df) == 0:
            return {'total_trades': 0, 'final_balance': self.balance,
                    'total_profit': 0, 'total_return': 0,
                    'profitable_trades': 0, 'win_rate': 0,
                    'initial_balance': self.initial_balance,
                    'trades': trades_df}

        sell_trades      = trades_df[trades_df['type'] == 'SELL']
        total_trades     = len(sell_trades)
        profitable       = len(sell_trades[sell_trades['profit'] > 0])
        win_rate         = (profitable / total_trades * 100) if total_trades > 0 else 0
        total_profit     = self.balance - self.initial_balance
        total_return     = (total_profit / self.initial_balance) * 100

        return {
            'initial_balance':  self.initial_balance,
            'final_balance':    self.balance,
            'total_profit':     total_profit,
            'total_return':     total_return,
            'total_trades':     total_trades,
            'profitable_trades': profitable,
            'win_rate':         win_rate,
            'trades':           trades_df
        }

# ============================================================
# ЭВОЛЮЦИЯ ПОРТФЕЛЯ
# ============================================================
def build_portfolio_evolution(df, stats):
    trades_df        = stats['trades']
    timestamps       = list(df['timestamp'])
    portfolio_values = []
    current_balance  = stats['initial_balance']
    current_position = 0

    # Строим словарь timestamp → сделка для быстрого поиска
    trade_map = {}
    for _, t in trades_df.iterrows():
        trade_map[t['timestamp']] = t

    for i in range(len(df)):
        row = df.iloc[i]
        if row['timestamp'] in trade_map:
            t = trade_map[row['timestamp']]
            if t['type'] == 'BUY':
                current_balance  = 0
                current_position = t['amount']
            else:
                current_balance  = t['balance']
                current_position = 0
        value = current_balance + current_position * row['close']
        portfolio_values.append(value)

    return timestamps, portfolio_values

# ============================================================
# ВСПОМОГАТЕЛЬНАЯ СТИЛИЗАЦИЯ ОСИ
# ============================================================
def _style_ax(ax):
    ax.set_facecolor('#12122a')
    ax.tick_params(colors='#aaaaaa', labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor('#444466')
    ax.grid(True, alpha=0.15, color='#aaaaaa')

# ============================================================
# ГЛАВНЫЙ ДАШБОРД
# ============================================================
def plot_all(df, stats, comparison):

    trades_df    = stats['trades']
    buy_signals  = df[df['signal'] ==  1]
    sell_signals = df[df['signal'] == -1]

    port_ts, port_vals = build_portfolio_evolution(df, stats)

    initial_price  = df['close'].iloc[0]
    buy_hold_vals  = [(p / initial_price) * stats['initial_balance']
                      for p in df['close']]

    sell_trades = (trades_df[trades_df['type'] == 'SELL'].copy()
                   if len(trades_df) > 0 else pd.DataFrame())

    # ── Фигура ────────────────────────────────────────────────────
    fig = plt.figure(figsize=(16, 9))
    fig.patch.set_facecolor('#1e1e2e')

    btn_height = 0.07
    gs = gridspec.GridSpec(
        3, 1, figure=fig,
        top=0.92, bottom=btn_height + 0.05,
        hspace=0.50
    )

    # ── Создаём ОСИ с уникальными label — это убирает предупреждения ──
    # Страница 1
    ax1_price = fig.add_subplot(gs[0], label='p1_price')
    ax1_cap   = fig.add_subplot(gs[1], label='p1_cap')
    ax1_vol   = fig.add_subplot(gs[2], label='p1_vol')

    # Страница 2
    ax2_main  = fig.add_subplot(gs[0], label='p2_main')
    ax2_diff  = fig.add_subplot(gs[1], label='p2_diff')
    ax2_bar   = fig.add_subplot(gs[2], label='p2_bar')

    # Страница 3
    ax3_bar   = fig.add_subplot(gs[0], label='p3_bar')
    ax3_pie   = fig.add_subplot(gs[1], label='p3_pie')
    ax3_cum   = fig.add_subplot(gs[2], label='p3_cum')

    pages = [
        [ax1_price, ax1_cap,  ax1_vol],
        [ax2_main,  ax2_diff, ax2_bar],
        [ax3_bar,   ax3_pie,  ax3_cum],
    ]
    page_titles = [
        '📈  Страница 1: Цена, Сигналы и Капитал',
        '⚖️   Страница 2: Сравнение стратегий',
        '📊  Страница 3: Анализ сделок',
    ]

    # ==============================================================
    # СТРАНИЦА 1
    # ==============================================================

    # ── График цены ───────────────────────────────────────────────
    _style_ax(ax1_price)
    ax1_price.set_title('Цена BTC/USDT  +  SMA(10) / SMA(30)  +  Сигналы',
                         color='white', fontsize=10, fontweight='bold', pad=5)
    ax1_price.plot(df['timestamp'], df['close'],
                   color='#cccccc', linewidth=1,   label='Цена BTC')
    ax1_price.plot(df['timestamp'], df['SMA_10'],
                   color='#4fc3f7', linewidth=1.5, label='SMA(10)', alpha=0.9)
    ax1_price.plot(df['timestamp'], df['SMA_30'],
                   color='#ff8a65', linewidth=1.5, label='SMA(30)', alpha=0.9)
    ax1_price.scatter(buy_signals['timestamp'],  buy_signals['close'],
                      color='#69f0ae', marker='^', s=120,
                      label='Покупка ▲', zorder=6)
    ax1_price.scatter(sell_signals['timestamp'], sell_signals['close'],
                      color='#ff5252', marker='v', s=120,
                      label='Продажа ▼', zorder=6)
    ax1_price.set_ylabel('Цена (USDT)', color='#aaaaaa', fontsize=9)
    ax1_price.legend(fontsize=8, loc='upper left',
                     facecolor='#2a2a3e', labelcolor='white', framealpha=0.8)

    # ── Эволюция капитала ─────────────────────────────────────────
    _style_ax(ax1_cap)
    ax1_cap.set_title('Эволюция капитала  (▲ = покупка,  ▼ = продажа)',
                       color='white', fontsize=10, fontweight='bold', pad=5)
    ax1_cap.plot(port_ts, port_vals,
                 color='#69f0ae', linewidth=2, label='SMA Cross')
    ax1_cap.axhline(y=stats['initial_balance'],
                    color='#4fc3f7', linestyle='--', linewidth=1,
                    label=f'Старт: ${stats["initial_balance"]:,.0f}')
    ax1_cap.fill_between(port_ts, stats['initial_balance'], port_vals,
                         where=[v >= stats['initial_balance'] for v in port_vals],
                         color='#69f0ae', alpha=0.15)
    ax1_cap.fill_between(port_ts, stats['initial_balance'], port_vals,
                         where=[v <  stats['initial_balance'] for v in port_vals],
                         color='#ff5252', alpha=0.15)

    # Точки сделок на графике капитала
    ts_set = set(port_ts)
    for _, trade in trades_df.iterrows():
        if trade['timestamp'] in ts_set:
            idx = port_ts.index(trade['timestamp'])
            val = port_vals[idx]
            color  = '#69f0ae' if trade['type'] == 'BUY' else '#ff5252'
            marker = '^'       if trade['type'] == 'BUY' else 'v'
            ax1_cap.scatter(trade['timestamp'], val,
                            color=color, marker=marker, s=90, zorder=6)
            # Подпись цены сделки
            ax1_cap.annotate(
                f"${trade['price']:,.0f}",
                xy=(trade['timestamp'], val),
                xytext=(0, 10 if trade['type'] == 'BUY' else -14),
                textcoords='offset points',
                fontsize=6, color=color, ha='center'
            )

    ax1_cap.set_ylabel('Капитал (USDT)', color='#aaaaaa', fontsize=9)
    ax1_cap.legend(fontsize=8, loc='upper left',
                   facecolor='#2a2a3e', labelcolor='white', framealpha=0.8)

    # ── Объём ─────────────────────────────────────────────────────
    _style_ax(ax1_vol)
    ax1_vol.set_title('Объём торгов', color='white',
                       fontsize=10, fontweight='bold', pad=5)
    ax1_vol.bar(df['timestamp'], df['volume'],
                color='#7c4dff', alpha=0.6, width=0.8)
    ax1_vol.set_ylabel('Объём (BTC)', color='#aaaaaa', fontsize=9)
    ax1_vol.set_xlabel('Дата',        color='#aaaaaa', fontsize=9)

    # ==============================================================
    # СТРАНИЦА 2
    # ==============================================================

    # ── Обе кривые на одном графике ───────────────────────────────
    _style_ax(ax2_main)
    ax2_main.set_title('Сравнение: SMA Cross vs Buy & Hold',
                        color='white', fontsize=10, fontweight='bold', pad=5)
    ax2_main.plot(df['timestamp'], buy_hold_vals,
                  color='#4fc3f7', linewidth=2,
                  label=f'Buy & Hold ({comparison["buy_hold_return"]:+.2f}%)', alpha=0.9)
    ax2_main.plot(port_ts, port_vals,
                  color='#69f0ae', linewidth=2,
                  label=f'SMA Cross ({stats["total_return"]:+.2f}%)', alpha=0.9)
    ax2_main.axhline(y=stats['initial_balance'],
                     color='gray', linestyle='--', linewidth=0.8, alpha=0.6)
    ax2_main.set_ylabel('Портфель (USDT)', color='#aaaaaa', fontsize=9)
    ax2_main.legend(fontsize=9, loc='upper left',
                    facecolor='#2a2a3e', labelcolor='white', framealpha=0.8)

    # ── Разница кривых ────────────────────────────────────────────
    _style_ax(ax2_diff)
    ax2_diff.set_title('Разница капитала  (SMA Cross − Buy & Hold)',
                        color='white', fontsize=10, fontweight='bold', pad=5)
    diff_vals = [s - b for s, b in zip(port_vals, buy_hold_vals)]
    ax2_diff.fill_between(port_ts, 0, diff_vals,
                          where=[d >= 0 for d in diff_vals],
                          color='#69f0ae', alpha=0.4, label='SMA лучше')
    ax2_diff.fill_between(port_ts, 0, diff_vals,
                          where=[d <  0 for d in diff_vals],
                          color='#ff5252', alpha=0.4, label='BH лучше')
    ax2_diff.plot(port_ts, diff_vals, color='white', linewidth=0.8)
    ax2_diff.axhline(0, color='gray', linewidth=0.6)
    ax2_diff.set_ylabel('Разница (USDT)', color='#aaaaaa', fontsize=9)
    ax2_diff.legend(fontsize=8, loc='upper left',
                    facecolor='#2a2a3e', labelcolor='white', framealpha=0.8)

    # ── Итоговый бар — FIX: используем числовые позиции ──────────
    _style_ax(ax2_bar)
    ax2_bar.set_title('Итоговая доходность (%)',
                       color='white', fontsize=10, fontweight='bold', pad=5)

    bar_labels = ['Buy & Hold', 'SMA Cross']
    bar_values = [comparison['buy_hold_return'], stats['total_return']]
    bar_colors = ['#4fc3f7' if v >= 0 else '#ff5252' for v in bar_values]
    bar_x      = [0, 1]          # ← числовые позиции вместо строк!

    bars = ax2_bar.bar(bar_x, bar_values,
                       color=bar_colors, alpha=0.85,
                       edgecolor='white', linewidth=0.8, width=0.4)
    ax2_bar.set_xticks(bar_x)
    ax2_bar.set_xticklabels(bar_labels, color='white', fontsize=10)
    ax2_bar.axhline(0, color='white', linewidth=0.6)
    ax2_bar.set_ylabel('Доходность (%)', color='#aaaaaa', fontsize=9)

    for bar, val in zip(bars, bar_values):
        offset = 0.4 if val >= 0 else -1.5
        ax2_bar.text(bar.get_x() + bar.get_width() / 2,
                     val + offset,
                     f'{val:+.2f}%',
                     ha='center', color='white',
                     fontsize=11, fontweight='bold')

    # ==============================================================
    # СТРАНИЦА 3
    # ==============================================================

    if len(sell_trades) > 0:

        # ── Бары прибыли ──────────────────────────────────────────
        _style_ax(ax3_bar)
        ax3_bar.set_title('Прибыль / убыток по каждой сделке',
                           color='white', fontsize=10, fontweight='bold', pad=5)
        bar_c = ['#69f0ae' if x > 0 else '#ff5252'
                 for x in sell_trades['profit']]
        x_pos = list(range(1, len(sell_trades) + 1))
        ax3_bar.bar(x_pos, sell_trades['profit'],
                    color=bar_c, alpha=0.85,
                    edgecolor='white', linewidth=0.5)
        ax3_bar.axhline(0, color='white', linewidth=0.6)
        ax3_bar.set_xlabel('Номер сделки', color='#aaaaaa', fontsize=9)
        ax3_bar.set_ylabel('Прибыль (USDT)', color='#aaaaaa', fontsize=9)
        ax3_bar.set_xticks(x_pos)

        for i, val in enumerate(sell_trades['profit'], 1):
            ax3_bar.text(i, val + (30 if val >= 0 else -80),
                         f'{val:+.0f}',
                         ha='center', color='white', fontsize=7.5)

        # ── Круговая диаграмма ────────────────────────────────────
        _style_ax(ax3_pie)
        ax3_pie.set_title('Соотношение прибыльных / убыточных',
                           color='white', fontsize=10, fontweight='bold', pad=5)
        prof   = len(sell_trades[sell_trades['profit'] >  0])
        unprof = len(sell_trades[sell_trades['profit'] <= 0])
        ax3_pie.pie([prof, unprof],
                    labels=[f'Прибыльные ({prof})', f'Убыточные ({unprof})'],
                    colors=['#69f0ae', '#ff5252'],
                    autopct='%1.1f%%',
                    startangle=90,
                    explode=(0.05, 0),
                    textprops={'color': 'white', 'fontsize': 9})

        # ── Кумулятивная прибыль ──────────────────────────────────
        _style_ax(ax3_cum)
        ax3_cum.set_title('Кумулятивная прибыль по сделкам',
                           color='white', fontsize=10, fontweight='bold', pad=5)
        cum = sell_trades['profit'].cumsum().tolist()
        ax3_cum.plot(range(1, len(cum) + 1), cum,
                     color='#ffd54f', linewidth=2,
                     marker='o', markersize=5,
                     label='Накопленная прибыль')
        ax3_cum.fill_between(range(1, len(cum) + 1), 0, cum,
                             where=[v >= 0 for v in cum],
                             color='#69f0ae', alpha=0.2)
        ax3_cum.fill_between(range(1, len(cum) + 1), 0, cum,
                             where=[v <  0 for v in cum],
                             color='#ff5252', alpha=0.2)
        ax3_cum.axhline(0, color='gray', linewidth=0.6)
        ax3_cum.set_xlabel('Номер сделки', color='#aaaaaa', fontsize=9)
        ax3_cum.set_ylabel('Кумулятивная прибыль (USDT)',
                           color='#aaaaaa', fontsize=9)
        ax3_cum.legend(fontsize=8, facecolor='#2a2a3e',
                       labelcolor='white', framealpha=0.8)

    else:
        for ax in [ax3_bar, ax3_pie, ax3_cum]:
            _style_ax(ax)
            ax.text(0.5, 0.5, 'Нет данных о сделках',
                    ha='center', va='center', color='white',
                    transform=ax.transAxes, fontsize=12)

    # ==============================================================
    # КНОПКИ ПЕРЕКЛЮЧЕНИЯ
    # ==============================================================
    current_page = [0]

    def show_page(n):
        for p_idx, axes in enumerate(pages):
            for ax in axes:
                ax.set_visible(p_idx == n)
        fig.suptitle(page_titles[n],
                     color='white', fontsize=12,
                     fontweight='bold', y=0.97)
        for b_idx, btn in enumerate(buttons):
            btn.color      = '#7c4dff' if b_idx == n else '#3a3a5c'
            btn.hovercolor = '#9c6dff' if b_idx == n else '#5a5a8c'
        fig.canvas.draw_idle()

    def make_callback(n):
        def cb(event):
            current_page[0] = n
            show_page(n)
        return cb

    btn_labels = ['Цена и Капитал', 'Сравнение', 'Анализ сделок']
    buttons    = []
    btn_w, btn_gap = 0.22, 0.04
    start_x = (1.0 - (3 * btn_w + 2 * btn_gap)) / 2

    for i, label in enumerate(btn_labels):
        bx     = start_x + i * (btn_w + btn_gap)
        ax_btn = fig.add_axes([bx, 0.01, btn_w, btn_height - 0.01],
                              label=f'btn_{i}')          # уникальный label
        btn = Button(ax_btn, label,
                     color='#3a3a5c', hovercolor='#5a5a8c')
        btn.label.set_color('white')
        btn.label.set_fontsize(10)
        btn.on_clicked(make_callback(i))
        buttons.append(btn)

    show_page(0)   # показываем первую страницу

    plt.savefig('trading_dashboard.png', dpi=150,
                bbox_inches='tight',
                facecolor=fig.get_facecolor())
    print('✓ Дашборд сохранён: trading_dashboard.png')
    plt.show()


# ================================================================
# ЗАПУСК
# ================================================================
if __name__ == '__main__':

    # 1. Данные
    df = get_binance_data('BTCUSDT', '1d', 365)
    print(df.head())
    print(f'Загружено {len(df)} записей')

    # 2. Индикаторы
    df['SMA_10'] = calculate_sma(df['close'], 10)
    df['SMA_30'] = calculate_sma(df['close'], 30)
    print(df[['timestamp', 'close', 'SMA_10', 'SMA_30']].tail(10))

    # 3. Сигналы
    df = generate_signals(df)
    signals = df[df['signal'] != 0][
        ['timestamp', 'close', 'SMA_10', 'SMA_30', 'signal']]
    print('\nТорговые сигналы:')
    print(signals)

    # 4. Бэктест
    simulator = TradingSimulator(initial_balance=10000, commission=0.001)
    stats     = simulator.run_backtest(df)

    # 5. Результаты в консоль
    print('\n' + '='*60)
    print('РЕЗУЛЬТАТЫ ТЕСТИРОВАНИЯ ТОРГОВОЙ СТРАТЕГИИ')
    print('='*60)
    print(f"Начальный капитал:          {stats['initial_balance']:>10.2f} USDT")
    print(f"Конечный капитал:           {stats['final_balance']:>10.2f} USDT")
    print(f"Общая прибыль:              {stats['total_profit']:>10.2f} USDT")
    print(f"Доходность:                 {stats['total_return']:>10.2f} %")
    print(f"Количество сделок:          {stats['total_trades']:>10}")
    print(f"Прибыльных сделок:          {stats['profitable_trades']:>10}")
    print(f"Процент прибыльных сделок:  {stats['win_rate']:>10.2f} %")
    print('='*60)

    if len(stats['trades']) > 0:
        sell_t = stats['trades'][stats['trades']['type'] == 'SELL']
        if len(sell_t) > 0:
            print(f"\nСредняя прибыль на сделку:  {sell_t['profit'].mean():>10.2f} USDT")
            print(f"Максимальная прибыль:        {sell_t['profit'].max():>10.2f} USDT")
            print(f"Максимальный убыток:         {sell_t['profit'].min():>10.2f} USDT")

    # 6. Сравнение с Buy & Hold
    initial_price = df['close'].iloc[0]
    final_price   = df['close'].iloc[-1]
    bh_return     = ((final_price - initial_price) / initial_price) * 100
    bh_profit     = stats['initial_balance'] * (bh_return / 100)
    bh_final      = stats['initial_balance'] + bh_profit

    comparison = {
        'buy_hold_return':    bh_return,
        'buy_hold_profit':    bh_profit,
        'buy_hold_final':     bh_final,
        'strategy_advantage': stats['total_return'] - bh_return
    }

    print('\n' + '='*60)
    print("СРАВНЕНИЕ СО СТРАТЕГИЕЙ 'КУПИ И ДЕРЖИ'")
    print('='*60)
    print(f"Buy & Hold:  {bh_return:+.2f}%  (${bh_final:,.2f})")
    print(f"SMA Cross:   {stats['total_return']:+.2f}%  (${stats['final_balance']:,.2f})")
    diff = comparison['strategy_advantage']
    print(f"{'✓' if diff > 0 else '✗'} Разница: {diff:+.2f}%")
    print('='*60)

    # 7. Дашборд
    plot_all(df, stats, comparison)

    print('\n✓ Файл сохранён: trading_dashboard.png')