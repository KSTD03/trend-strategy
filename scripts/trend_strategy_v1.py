#!/usr/bin/env python3
"""
趋势策略 v1 — 中短期动量/趋势跟踪
设计: 全A筛选→多因子评分→候选池(20只)→严格入场/出场/仓位管理
适合: BULL + OSCILLATE 市场环境
"""
import sys, time, json, os, sqlite3, pickle
import numpy as np; import pandas as pd
from pathlib import Path; from datetime import date, timedelta, datetime
from collections import defaultdict

WORKSPACE="/home/quant/.openclaw/workspace"; sys.path.insert(0,WORKSPACE)
OUT_DIR=Path(WORKSPACE)/"output/trend_v1"
OUT_DIR.mkdir(parents=True,exist_ok=True)

import logging
logging.basicConfig(level=logging.INFO,format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",handlers=[logging.StreamHandler(),
        logging.FileHandler(str(OUT_DIR/"run.log"),mode="w")])
log=logging.getLogger("trend_v1")

# ============================================================
# 参数
# ============================================================
INITIAL_CAPITAL=1_000_000
MAX_POSITIONS=15; TARGET_POSITIONS=12
MAX_POSITION_PCT=0.05   # 单票最大5%
TOP_N=20                # 候选池大小
MAX_INDUSTRY_PCT=0.30   # 同行业最多30%

# 入场
RSI_MIN=40; RSI_MAX=70
VOL_RATIO_MIN=1.2

# 出场
STOP_LOSS=-0.08
TRAIL_TRIGGER1=0.12; TRAIL_RETRACE1=0.04
TRAIL_TRIGGER2=0.25; TRAIL_RETRACE2=0.06
TIME_STOP_DAYS=20; TIME_STOP_MIN_RET=0.01
FLASH_CRASH=-0.07

# 仓位管理(沪深300)
HS_STRONG=(1.0, 0.70)    # MA5>MA20 & 指数>MA60
HS_WEAK=(0.6, 0.40)      # 指数>MA60 but MA5≤MA20
HS_BEAR=(0.0, 0.00)      # 指数≤MA60 → 空仓

# 回撤斩仓
DD_HALF=-0.08; DD_CLEAR=-0.12; DD_COOLDOWN=3

# ============================================================
# 数据加载
# ============================================================
DATA_CACHE="/tmp/daily_data_cache.pkl"
log.info("载入日线数据...")
if os.path.exists(DATA_CACHE):
    with open(DATA_CACHE,'rb') as f: data=pickle.load(f)
else:
    from scripts.task3_v21_backtest import load_data
    data=load_data(max_stocks=0)
    with open(DATA_CACHE,'wb') as f: pickle.dump(data,f)
all_dates=sorted(data.keys())
bt_start="2015-01-01"; bt_end="2026-04-30"
log.info(f"  日期: {all_dates[0]} ~ {all_dates[-1]}, {len(all_dates)}天")

log.info("载入沪深300...")
csi=pd.read_csv(str(Path(WORKSPACE)/"data/index_sh000300.csv"))
csi['date']=pd.to_datetime(csi['date']).dt.strftime('%Y-%m-%d')
csi_dates=set(csi['date'])
csi_data={r['date']: (r['open'],r['high'],r['low'],r['close'],r['volume']) for _,r in csi.iterrows()}
log.info(f"  沪深300: {len(csi_data)}天")

log.info("载入财务数据...")
FIN_DIR="/home/quant/tushare_data/financial"
fina=pd.read_parquet(str(Path(FIN_DIR)/"table_fina_indicator.parquet"))
inc=pd.read_parquet(str(Path(FIN_DIR)/"table_income.parquet"))
log.info(f"  财务指标: {len(fina)}行, {fina['ts_code'].nunique()}只")
log.info(f"  利润表: {len(inc)}行")

# ============================================================
# 财务数据预处理
# ============================================================
def to_qlib(c):
    if not c: return c
    if c.endswith('.SH'): return 'sh.'+c[:-3]
    if c.endswith('.SZ'): return 'sz.'+c[:-3]
    if c.endswith('.BJ'): return 'bj.'+c[:-3]
    return c

# 构建股票代码映射
fina['code']=fina['ts_code'].apply(to_qlib)
inc['code']=inc['ts_code'].apply(to_qlib)

# 构建 ROE 缓存: {code: [(end_date, roe), ...]}
roe_cache=defaultdict(list)
for _,r in fina[fina['roe'].notna()].iterrows():
    end_date_str=str(r['end_date'])
    yr=end_date_str[:4]; mo=end_date_str[4:6]
    quarter_date=f"{yr}-{mo}-01"  # 用月份第一天做索引
    roe_cache[r['code']].append((quarter_date, r['roe']))
for k in roe_cache:
    roe_cache[k].sort(key=lambda x:x[0], reverse=True)

# 构建营收缓存: {code: [(end_date, revenue), ...]}
rev_cache=defaultdict(list)
for _,r in inc[inc['revenue'].notna()].iterrows():
    end_date_str=str(r['end_date'])
    yr=end_date_str[:4]; mo=end_date_str[4:6]
    quarter_date=f"{yr}-{mo}-01"
    rev_cache[r['code']].append((quarter_date, r['revenue']))
for k in rev_cache:
    rev_cache[k].sort(key=lambda x:x[0], reverse=True)

def get_financial(code, ds):
    """获取给定日期前的最新财务数据: (roe, rev_yoy)"""
    roe=None; rev=None; rev_yoy=None
    # ROE
    qlist=roe_cache.get(code, [])
    for qd, v in qlist:
        if qd<=ds:
            roe=v; break
    # 营收
    rlist=rev_cache.get(code, [])
    for qd, v in rlist:
        if qd<=ds:
            rev=v
            # 找去年同期的营收
            yr=int(qd[:4])-1; mo=qd[5:7]
            last_yr=f"{yr}-{mo}-01"
            for qd2, v2 in rlist:
                if qd2==last_yr:
                    rev_yoy=v/v2-1 if v2>0 else None
                    break
            break
    return roe, rev_yoy

# ============================================================
# 工具函数
# ============================================================
def calc_ema(prices, period):
    if len(prices)<period: return None
    alpha=2/(period+1)
    ema=prices[0]
    for p in prices[1:]:
        ema=ema+alpha*(p-ema)
    return ema

def calc_sma(arr, period):
    if len(arr)<period: return None
    return sum(arr[-period:])/period

def calc_rsi(prices, period=14):
    if len(prices)<period+1: return 50.0
    gains=[]; losses=[]
    for i in range(-period,0):
        d=prices[i]-prices[i-1]
        if d>=0: gains.append(d); losses.append(0)
        else: gains.append(0); losses.append(-d)
    avg_gain=sum(gains)/period; avg_loss=sum(losses)/period
    if avg_loss==0: return 100.0
    rs=avg_gain/avg_loss
    return 100-100/(1+rs)

def calc_atr(bars, period=14):
    """bars: list of (high, low, close)"""
    if len(bars)<period+1: return None
    trs=[]
    for i in range(1,len(bars)):
        h,l,c_prev=bars[i][0],bars[i][1],bars[i-1][2]
        trs.append(max(h-l, abs(h-c_prev), abs(l-c_prev)))
    if len(trs)<period: return None
    return sum(trs[-period:])/period

def get_next_trade_date(ds, dates):
    idx=dates.index(ds)
    if idx+1<len(dates): return dates[idx+1]
    return None

def to_ts_code(qlib_code):
    """sh.600000 -> 600000.SH"""
    parts=qlib_code.split(".")
    if len(parts)!=2: return qlib_code
    m={"sh":"SH","sz":"SZ","bj":"BJ"}
    return f"{parts[1]}.{m.get(parts[0],parts[0].upper())}"

# ============================================================
# HS300 环境判断
# ============================================================
class HS300Env:
    def __init__(self):
        self.closes=[]; self.dates=[]
    
    def update(self, ds, ohlcv):
        if ohlcv[3]<=0: return
        self.dates.append(ds); self.closes.append(ohlcv[3])
    
    def get_ma(self, period):
        if len(self.closes)<period: return None
        return sum(self.closes[-period:])/period
    
    def get_status(self):
        """返回 (cap_ratio, desc)"""
        if len(self.closes)<60: return (HS_STRONG[1], "预热期")
        ma5=self.get_ma(5); ma20=self.get_ma(20); ma60=self.get_ma(60)
        if ma5 is None or ma20 is None or ma60 is None: return (HS_STRONG[1], "预热期")
        above_ma60=self.closes[-1]>ma60
        golden=self.closes[-1]>ma5>ma20  # 直接用收盘价替代MA5精确计算
        # 精确MA5
        ma5_exact=sum(self.closes[-5:])/5 if len(self.closes)>=5 else ma5
        
        if above_ma60 and ma5_exact>ma20:
            # 强势: 指数>MA60 且 MA5>MA20
            ratio=min(HS_STRONG[1], HS_STRONG[0])
            return (ratio if ratio>=0 else 0, "强势")
        elif above_ma60:
            # 震荡偏强: 指数>MA60 但 MA5≤MA20
            ratio=HS_WEAK[1]
            return (ratio, "震荡偏强")
        else:
            # 熊市: 指数≤MA60
            ratio=HS_BEAR[1]
            return (ratio, "空仓")
    
    def get_ma_status(self):
        """返回 MA5 是否上穿 MA20 (金叉)"""
        if len(self.closes)<21: return False
        ma5=sum(self.closes[-5:])/5 if len(self.closes)>=5 else None
        ma20=sum(self.closes[-20:])/20
        ma5_prev=sum(self.closes[-6:-1])/5 if len(self.closes)>=6 else None
        if ma5 is None or ma5_prev is None: return False
        return ma5_prev<=ma20 and ma5>ma20  # 金叉

# ============================================================
# 选股引擎
# ============================================================
class StockSelector:
    def __init__(self, data, all_dates, get_fin_func):
        self.data=data
        self.all_dates=all_dates
        self.get_fin=get_fin_func
        self.stock_history=defaultdict(list)  # code->[(ds, o,h,l,c,v)]
        self.rsi_cache={}  # code->latest_rsi
        self._cached_hovert=defaultdict(list)
        self._pool_cache={}  # date->candidates
    
    def update(self, ds, dd):
        """每日更新所有股票的历史数据"""
        for s,b in dd.items():
            self.stock_history[s].append((ds,b.get("open",0),b.get("high",0),b.get("low",0),b.get("close",0),b.get("volume",0)))
            if len(self.stock_history[s])>300:
                self.stock_history[s]=self.stock_history[s][-300:]
    
    def _is_st_star(self, code):
        """简化ST检测: 名称包含ST的通常盘中有异常"""
        return False  # 通过股价和市值过滤更可靠
    
    def _calc_scores(self, ds, dd):
        """对全市场股票打分，返回排序后的候选池"""
        candidates=[]
        
        for s,b in dd.items():
            hist=self.stock_history.get(s,[])
            if len(hist)<60: continue
            
            cp=b.get("close",0); vol=b.get("volume",0)
            if cp<=0: continue
            
            # ─── 硬性过滤 ───
            # 1. 股价>=2元
            if cp<2.0: continue
            # 2. 最近5日无连续涨跌停(±10%判定)
            recent=hist[-10:]
            limit_hit=False
            for h in recent[-5:]:
                if len(recent)>=2:
                    pct=(h[4]-recent[max(0,recent.index(h)-1)][4])/recent[max(0,recent.index(h)-1)][4]
                    if abs(pct)>=0.095: limit_hit=True; break
            if limit_hit: continue
            
            # ─── 因子计算 ───
            closes=[h[4] for h in hist]
            highs=[h[2] for h in hist]
            lows=[h[3] for h in hist]
            
            # 趋势强度因子(40%)
            ret20=(closes[-1]-closes[-21])/max(closes[-21],0.01) if len(closes)>=21 else 0
            ret60=(closes[-1]-closes[-61])/max(closes[-61],0.01) if len(closes)>=61 else 0
            trend_score=ret20*0.6+ret60*0.4
            
            # 波动率调整动量(20%)
            bars=[(highs[i],lows[i],closes[i]) for i in range(len(closes))]
            atr20=calc_atr(bars,20)
            ret20d=(closes[-1]-closes[-21])/max(closes[-21],0.01) if len(closes)>=21 else 0
            vol_mom=ret20d/max(atr20,0.01) if atr20 and atr20>0 else 0
            
            # 成交量活跃度(20%)
            vol5=sum([h[5] for h in hist[-5:]])/5 if len(hist)>=5 else vol
            vol60=sum([h[5] for h in hist[-60:]])/60 if len(hist)>=60 else vol
            vol_ratio=vol5/max(vol60,1)
            vol_score=min(vol_ratio,3.0)  # cap at 3x
            
            # 财务质量(20%)
            roe, rev_yoy=self.get_fin(s,ds)
            fin_score=1.0 if (roe is not None and roe>8.0) else 0.0
            # 营收增长加分
            if rev_yoy is not None and rev_yoy>0.10:
                fin_score=1.0
            
            candidates.append((s, trend_score, vol_mom, vol_score, fin_score, cp, vol))
        
        if not candidates:
            return []
        
        # ─── 横截面标准化 ───
        scores=np.array([[c[1],c[2],c[3],c[4]] for c in candidates])
        means=np.nanmean(scores,axis=0)
        stds=np.nanstd(scores,axis=0)
        stds=np.where(stds<1e-8,1,stds)
        zs=(scores-means)/stds
        zs=np.clip(zs,-2,2)
        
        # 总分
        total_scores=zs[:,0]*0.4+zs[:,1]*0.2+zs[:,2]*0.2+zs[:,3]*0.2
        
        # 排序
        ranked=sorted(zip([c[0] for c in candidates], total_scores, [c[5] for c in candidates]),
                       key=lambda x:-x[1])
        
        return ranked[:50]  # 返回前50给行业控制器
    
    def select_pool(self, ds, dd):
        """行业控制后返回候选池(最多20只)"""
        if ds in self._pool_cache:
            return self._pool_cache[ds]
        
        ranked=self._calc_scores(ds, dd)
        if not ranked:
            return []
        
        # 行业控制(简化: 用代码前缀替代完整行业映射)
        candidates=[]
        industry_count={}
        
        for sym, score, price in ranked:
            # 行业代码: 用前3位数字
            ind_code=sym.split('.')[1][0:3] if '.' in sym else sym[:3]
            
            if industry_count.get(ind_code,0)/max(len(candidates),1)>MAX_INDUSTRY_PCT:
                continue
            
            candidates.append(sym)
            industry_count[ind_code]=industry_count.get(ind_code,0)+1
            
            if len(candidates)>=TOP_N:
                break
        
        self._pool_cache[ds]=candidates
        return candidates

# ============================================================
# 主回测
# ============================================================
t0=time.time()
log.info(f"{'='*55}")
log.info(f"🔰 趋势策略 v1 — 全A选股 | 中短期动量")
log.info(f"{'='*55}")

# 初始化
hs300=HS300Env()
selector=StockSelector(data, all_dates, get_financial)

# 预热
wd=[d for d in all_dates if d<bt_start]
bd=[d for d in all_dates if bt_start<=d<=bt_end]
log.info(f"  预热: {len(wd)}天 | 回测: {len(bd)}天")

for ds in wd:
    dd=data.get(ds,{})
    if not dd: continue
    selector.update(ds, dd)
    if ds in csi_data:
        hs300.update(ds, csi_data[ds])

# 回测状态
cash=INITIAL_CAPITAL
peak_eq=INITIAL_CAPITAL
positions={}  # sym -> {entry_price, entry_date, shares, stop_price, peak_price, ...}
trades=[]
eq_curve=[]
cooling={}  # sym -> cool_until_date
pool_stats=defaultdict(int)
enter_stats=defaultdict(int)
exit_stats=defaultdict(int)
yearly_returns={}

# DD斩仓状态
dd_reduce=False
dd_clear=False
dd_cooldown_until=None

log.info("回测开始...")
for di, ds in enumerate(bd):
    tdt=date.fromisoformat(ds)
    dd=data.get(ds,{})
    if not dd: continue
    
    # 更新HS300环境
    if ds in csi_data:
        hs300.update(ds, csi_data[ds])
    
    cap_ratio, env_desc=hs300.get_status()
    
    # 更新选股器
    selector.update(ds, dd)
    
    # DD斩仓检查
    if dd_cooldown_until and tdt<=dd_cooldown_until:
        cap_ratio=0.0  # 冷却期内完全空仓
    elif dd_clear:
        cap_ratio=cap_ratio*0.5  # 清仓后重新半仓
    
    # ─── 出场检查 (先处理再入场) ───
    to_close=[]
    for sym, pos in list(positions.items()):
        if sym not in dd: continue
        cp=dd[sym].get("close",0)
        if cp<=0: continue
        pos["_last_price"]=cp
        pos["peak_price"]=max(pos["peak_price"],cp)
        
        hold_days=(tdt-date.fromisoformat(pos["entry_date"])).days
        pnl=(cp-pos["entry_price"])/pos["entry_price"]
        peak_pnl=(pos["peak_price"]-pos["entry_price"])/pos["entry_price"]
        
        # 1. 固定止损
        mid_low=dd[sym].get("low",cp)
        if mid_low<=pos["entry_price"]*(1+STOP_LOSS):
            to_close.append((sym, "stop_loss", cp, hold_days, pnl))
            continue
        
        # 2. 移动止盈
        if peak_pnl>=TRAIL_TRIGGER2 and cp/pos["peak_price"]<=1-TRAIL_RETRACE2:
            to_close.append((sym, "trailing_stop_2", cp, hold_days, pnl))
            continue
        if peak_pnl>=TRAIL_TRIGGER1 and cp/pos["peak_price"]<=1-TRAIL_RETRACE1:
            to_close.append((sym, "trailing_stop_1", cp, hold_days, pnl))
            continue
        
        # 3. 趋势破位: 收盘价连续2日低于MA20
        hist=selector.stock_history.get(sym,[])
        if len(hist)>=21:
            closes=[h[4] for h in hist[-21:]]
            ma20=sum(closes)/20  # 前20日算MA20
            # 检查收盘价
            if cp<ma20:
                # 看昨天是否也低于MA20
                ma20_y=sum([h[4] for h in hist[-21:-1]])/20
                if hist[-2][4]<ma20_y:
                    to_close.append((sym, "ma20_break", cp, hold_days, pnl))
                    continue
        
        # 4. 时间止损
        if hold_days>=TIME_STOP_DAYS and pnl<TIME_STOP_MIN_RET:
            to_close.append((sym, "time_stop", cp, hold_days, pnl))
            continue
        
        # 5. 异常波动
        if pnl<=FLASH_CRASH and dd[sym].get("close",cp)>=cp:
            # 检查是否跌停(排除正常低开)
            prev_cp=pos.get("_prev_close",pos["entry_price"])
            if (cp-prev_cp)/prev_cp<=FLASH_CRASH:
                to_close.append((sym, "flash_crash", cp, hold_days, pnl))
                continue
    
    for sym, reason, price, hold, pnl in to_close:
        p=positions.pop(sym, None)
        if not p: continue
        shares=p["shares"]
        # 简化为收盘价卖出(含佣金0.03%+印花税0.1%)
        sell_net=shares*price*0.999*0.9987  # 简化
        cash+=sell_net
        exit_stats[reason]+=1
        trades.append({"date":ds,"symbol":sym,"action":"SELL","price":round(price,3),
            "shares":shares,"pnl_pct":round(pnl*100,2),"reason":reason,"hold_days":hold})
        if reason in ("stop_loss","flash_crash"):
            cooling[sym]=tdt+timedelta(days=5)
    
    # 净值检查 → 回撤斩仓
    eq_value=cash+sum(p2["shares"]*dd.get(s2,{}).get("close",p2["_last_price"]) for s2,p2 in positions.items())
    peak_eq=max(peak_eq, eq_value)
    dd_pct=(eq_value/peak_eq-1)*100
    eq_curve.append({"date":ds,"nav":round(eq_value,2),"dd":round(dd_pct,2)})
    
    if not dd_clear and dd_pct<=DD_CLEAR*100:
        # 清仓
        for s2,p2 in list(positions.items()):
            hd2=(tdt-date.fromisoformat(p2["entry_date"])).days
            sp=dd.get(s2,{}).get("close",p2.get("_last_price",p2["entry_price"]))
            sell_net2=p2["shares"]*sp*0.999*0.9987
            cash+=sell_net2; exit_stats["dd_clear"]+=1
            trades.append({"date":ds,"symbol":s2,"action":"SELL","price":round(sp,3),
                "shares":p2["shares"],"pnl_pct":round((sp/p2["entry_price"]-1)*100,2),
                "reason":"dd_clear","hold_days":hd2})
        positions={}
        dd_clear=True; dd_cooldown_until=tdt+timedelta(days=DD_COOLDOWN)
        log.info(f"  ⚠️ DD清仓触发: {ds} dd={dd_pct:.1f}%")
        continue
    elif not dd_reduce and dd_pct<=DD_HALF*100 and not dd_clear:
        # 半仓(卖出一半)
        to_sell=list(positions.keys())
        for s2 in to_sell[::2]:  # 卖一半
            p2=positions.pop(s2,None)
            if not p2: continue
            hd=(tdt-date.fromisoformat(p2["entry_date"])).days
            sp=dd.get(s2,{}).get("close",p2.get("_last_price",p2["entry_price"]))
            sell_net3=p2["shares"]*sp*0.999*0.9987
            cash+=sell_net3; exit_stats["dd_half"]+=1
            trades.append({"date":ds,"symbol":s2,"action":"SELL","price":round(sp,3),
                "shares":p2["shares"],"pnl_pct":round((sp/p2["entry_price"]-1)*100,2),
                "reason":"dd_half","hold_days":hd})
        dd_reduce=True
        log.info(f"  ⚠️ DD半仓触发: {ds} dd={dd_pct:.1f}%")
    
    # ─── 入场 ───
    if cap_ratio>0 and len(positions)<MAX_POSITIONS:
        pool=selector.select_pool(ds, dd)
        pool_stats["selected"]+=len(pool)
        
        for sym in pool:
            if len(positions)>=MAX_POSITIONS: break
            if sym in positions: continue
            if sym in cooling and tdt<=cooling[sym]: continue
            if sym not in dd: continue
            
            hist=selector.stock_history.get(sym,[])
            if len(hist)<21: continue
            closes=[h[4] for h in hist]
            
            cp=dd[sym].get("close",0)
            if cp<=0: continue
            
            # ─── 入场条件 ───
            
            # 1. 价格 > MA20
            ma20=sum(closes[-20:])/20
            if cp<=ma20: continue
            
            # 2. MA5 金叉 MA20 (或前日已金叉)
            ma5=sum(closes[-5:])/5 if len(closes)>=5 else cp
            ma5_prev=sum(closes[-6:-1])/5 if len(closes)>=6 else cp
            if not (ma5_prev<=ma20 and ma5>ma20) and not (ma5>ma20): continue
            
            # 3. RSI 40~70
            rsi=calc_rsi(closes)
            if rsi<RSI_MIN or rsi>RSI_MAX: continue
            
            # 4. 成交量 > 1.2倍5日均量
            vols=[h[5] for h in hist[-5:]]
            avg_vol=sum(vols)/5 if vols else 0
            current_vol=dd[sym].get("volume",0)
            if avg_vol>0 and current_vol<avg_vol*VOL_RATIO_MIN: continue
            
            # ─── 计算仓位 ───
            target_cash=cash*cap_ratio
            total_inv=sum(p3["cost"] for p3 in positions.values())
            available=target_cash-total_inv
            if available<=0: continue
            
            # 得分位置决定仓位大小
            pool_idx=pool.index(sym) if sym in pool else 99
            pos_pct=0.03 if pool_idx<5 else 0.02  # 前5名3%, 其余2%
            pos_pct=min(pos_pct, MAX_POSITION_PCT)
            pos_pct=min(pos_pct, available/target_cash if target_cash>0 else 0.05)
            
            amount=target_cash*pos_pct
            shares=int(amount/cp/100)*100
            if shares<=0: continue
            cost=shares*cp*1.0003  # +佣金
            if cost>cash or cost<=0: continue
            
            # 买入
            positions[sym]={"entry_price":cp,"entry_date":ds,"shares":shares,
                "stop_price":cp*(1+STOP_LOSS),"peak_price":cp,"cost":cost,
                "_last_price":cp,"_prev_close":cp}
            cash-=cost
            enter_stats["total_buys"]+=1
            trades.append({"date":ds,"symbol":sym,"action":"BUY","price":round(cp,3),
                "shares":shares,"rsi":round(rsi,1),"env":env_desc,"rank":pool_idx+1})
    
    # 记录_prev_close用于闪崩检测
    for sym in positions:
        if sym in dd:
            positions[sym]["_prev_close"]=dd[sym].get("close",positions[sym]["_last_price"])
    
    if (di+1)%500==0 or di==len(bd)-1:
        log.info(f"  [{ds}]({di+1}/{len(bd)}) NAV={eq_value:,.0f} pos={len(positions)} trades={len(trades)} {env_desc}")

# ============================================================
# 结果输出
# ============================================================
eq_df=pd.DataFrame(eq_curve)
eq_df.to_csv(str(OUT_DIR/"equity.csv"),index=False)
trades_df=pd.DataFrame(trades)
trades_df.to_csv(str(OUT_DIR/"trades.csv"),index=False)

rets=eq_df['nav'].pct_change().dropna()
sharpe=np.mean(rets)/max(np.std(rets),1e-8)*np.sqrt(252)
md=eq_df['dd'].min()
tot=(eq_df.iloc[-1]['nav']/INITIAL_CAPITAL-1)*100
n_years=len(bd)/252
ann_ret=((1+tot/100)**(1/max(n_years,1))-1)*100

sells=trades_df[trades_df["action"]=="SELL"]
wins=sells[sells["pnl_pct"]>0]
wr=len(wins)/max(len(sells),1)*100
aw=wins["pnl_pct"].mean() if len(wins)>0 else 0
al=sells[sells["pnl_pct"]<=0]["pnl_pct"].mean() if len(sells[sells["pnl_pct"]<=0])>0 else 0
wlr=abs(aw/max(al,0.01)) if al<0 else 9999

# 逐年
for y in range(2015,2027):
    ys=str(y); yeq=eq_df[eq_df["date"].str.startswith(ys)]
    if len(yeq)<10: continue
    yr_=(yeq.iloc[-1]["nav"]/yeq.iloc[0]["nav"]-1)*100
    ysel=sells[sells["date"].str.startswith(ys)]
    ywin=ysel[ysel["pnl_pct"]>0]
    yearly_returns[ys]={"return_pct":round(yr_,2),"n_trades":len(ysel),
        "win_rate":round(len(ywin)/max(len(ysel),1)*100,1),
        "max_dd":round(yeq["dd"].min(),2)}

exit_analysis={}
for r in sells["reason"].unique():
    sub=sells[sells["reason"]==r]; pnls=sub["pnl_pct"]
    exit_analysis[r]={"count":len(sub),"avg_pnl":round(pnls.mean(),2),
        "avg_hold_days":round(sub["hold_days"].mean(),1),
        "win_rate":round((pnls>0).sum()/max(len(sub),1)*100,1)}

summary={"total_return_pct":round(tot,2),"ann_return_pct":round(ann_ret,2),
    "sharpe":round(sharpe,4),"max_drawdown_pct":round(md,2),
    "win_rate_pct":round(wr,1),"n_buys":len(trades_df[trades_df["action"]=="BUY"]),
    "n_sells":len(sells),"profit_loss_ratio":round(wlr,2),
    "avg_win_pct":round(aw,2),"avg_loss_pct":round(al,2),
    "total_trades":len(sells),"yearly_returns":yearly_returns,
    "exit_reasons":exit_analysis,"final_nav":round(eq_df.iloc[-1]["nav"],2),
    "elapsed_seconds":round(time.time()-t0,1)}
with open(str(OUT_DIR/"summary.json"),"w") as f: json.dump(summary,f,indent=2)

print(f"\n{'='*65}")
print(f"📊 趋势策略 v1 — 中短期动量跟踪")
print(f"{'='*65}")
print(f"  夏普: {sharpe:.4f} | 总收益: {tot:+.2f}% | 年化: {ann_ret:+.2f}%")
print(f"  回撤: {md:.2f}% | 胜率: {wr:.1f}% | 交易: {len(sells)} | 盈亏比: {wlr:.2f}")
print(f"  终值: {eq_df.iloc[-1]['nav']:,.0f} | 耗时: {time.time()-t0:.0f}s")
print(f"\n{'─'*55}\n逐年\n{'─'*55}")
print(f"{'年份':>6s}  {'收益':>8s}  {'交易':>6s}  {'胜率':>7s}  {'回撤':>8s}")
for y,yd in sorted(yearly_returns.items()):
    print(f"{y:>6s}  {yd['return_pct']:>+7.2f}%  {yd['n_trades']:>5d}  {yd['win_rate']:>5.1f}%  {yd['max_dd']:>7.2f}%")
print(f"\n{'─'*55}\n退出原因\n{'─'*55}")
for r,d in sorted(exit_analysis.items(),key=lambda x:-x[1]["count"]):
    p=d["count"]/max(len(sells),1)*100
    print(f"  {r:<20s}  {d['count']:>4d}({p:3.0f}%)  avg={d['avg_pnl']:>+.2f}%  hold={d['avg_hold_days']:.0f}d  wr={d['win_rate']:.0f}%")

log.info(f"✅ 趋势策略完成 ({time.time()-t0:.0f}s)")
