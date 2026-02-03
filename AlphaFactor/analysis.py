import warnings
import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Union, TYPE_CHECKING
from scipy import stats as scipy_stats

if TYPE_CHECKING:
    from .engine import Factor

from .console import print

_DEFAULT_HORIZONS = [1, 5, 10, 20]

class FactorAnalyzer:
    def __init__(self, factors, prices: Dict[str, 'Factor'],
                 horizons: Optional[List[int]] = None,
                 return_method: str = 'open_to_close'):
        
        '''
        prices: 應包含{'open': Factor, 'high': Factor, 'low': Factor, 'close': Factor}
        return_method: 'open_to_close' 或 'worst_case'
        '''
        self.factors = factors if isinstance(factors, list) else [factors]
        self.prices = prices
        self.horizons = horizons or _DEFAULT_HORIZONS
        self.return_method = return_method
        self._forward_returns = None
        self._ic_cache = None
        self._stats_cache = None
        self._corr_cache = None

    def _compute_forward_returns(self) -> Dict[int, pd.DataFrame]:
        if self._forward_returns is not None:
            return self._forward_returns
        
        self._forward_returns = {}

        close_pivot = self.prices['close'].data.pivot(
                index='timestamp', columns='symbol', values='factor'
        )
        open_pivot = self.prices['open'].data.pivot(
                index='timestamp', columns='symbol', values='factor'
        )

        for h in self.horizons:
            if self.return_method == 'open_to_close':
                # 標準方式：t 時刻看到訊號，t+h 時刻賣出
                # R = Close(t+h) / Open(t+1) - 1
                self._forward_returns[h] = close_pivot.shift(-h) / open_pivot.shift(-1) - 1

            elif self.return_method == 'worst_case':
                # 最糟情況：t 時刻看到訊號
                # 入場：t+1 時刻的最高價 (買貴)
                # 出場：t+h 時刻的最低價 (賣便宜)
                high_pivot = self.prices['high'].data.pivot(
                    index='timestamp', columns='symbol', values='factor'
                )
                low_pivot = self.prices['low'].data.pivot(
                    index='timestamp', columns='symbol', values='factor'
                )

                buy_price = high_pivot.shift(-1)
                sell_price = low_pivot.shift(-h)
                self._forward_returns[h] = (sell_price / buy_price) - 1

        return self._forward_returns
    
    def correlation(self, method: str = 'pearson') -> pd.DataFrame:
        if len(self.factors) < 2:
            warnings.warn('要有至少兩個因子才能計算因子相關性')
            return pd.DataFrame()
        
        aligned_data = {}
        for f in self.factors:
            signal_factor = f.signal()
            pivot = signal_factor.data.pivot(index='timestamp', columns='symbol', values='factor')
            aligned_data[f.name] = pivot.stack()
        
        df = pd.DataFrame(aligned_data).dropna()

        if df.empty or len(df) < 2:
            warnings.warn('資料缺失或不足')
            return pd.DataFrame()
        
        return df.corr(method=method)
    
    def ic(self, method: str = 'spearman') -> Dict[str, Dict]:
        if self._ic_cache is not None:
            return self._ic_cache
        
        fwd_rets = self._compute_forward_returns()
        results = {}

        for factor in self.factors:
            factor_pivot = factor.data.pivot(
                index='timestamp', columns='symbol', values='factor'
            )

            factor_results = {}
            for h in self.horizons:
                fwd_ret = fwd_rets[h]
                # 計算「既有因子數值、又有對應未來回報」的天數
                aligned_factor, aligned_ret = factor_pivot.align(fwd_ret, join='inner')

                # 這會產生一個時間序列IC_t，代表每一天該因子對全市場股票報酬的解釋力。
                ic_series = self._compute_ic_vectorized(aligned_factor, aligned_ret, method)

                if len(ic_series) > 0:
                    ic_arr = ic_series.values
                    ic_mean = np.nanmean(ic_arr)
                    ic_std = np.nanstd(ic_arr)
                    # 如果一個因子平均 IC 很高，但每天波動劇烈（一下子正相關、一下子負相關），其 IR 就會很低，代表不可靠。
                    ir = ic_mean / ic_std if ic_std > 0 else 0
                    # 若 |t| > 2，在統計學上通常認為該因子具有顯著的預測能力，而非隨機噪音。
                    t_stat = ic_mean / (ic_std / np.sqrt(len(ic_arr))) if ic_std > 0 else 0

                    factor_results[h] = {
                        'ic_mean': ic_mean,
                        'ic_std': ic_std,
                        'ir': ir,
                        't_stat': t_stat,
                        'ic_series': ic_series
                    }
                else:
                    factor_results[h] = {
                        'ic_mean': np.nan,
                        'ic_std': np.nan,
                        'ir': np.nan,
                        't_stat': np.nan,
                        'ic_series': pd.Series(dtype=float)
                    }

            results[factor.name] = factor_results

        self._ic_cache = results
        return results
    
    def _compute_ic_vectorized(self, factor_pivot: pd.DataFrame,
                               ret_pivot: pd.DataFrame, method: str) -> pd.Series:
        if method == 'spearman':
            f_data = factor_pivot.rank(axis=1, na_option='keep')
            r_data = ret_pivot.rank(axis=1, na_option='keep')
        else:
            f_data = factor_pivot
            r_data = ret_pivot
        
        valid_mask = factor_pivot.notna() & ret_pivot.notna()
        valid_count = valid_mask.sum(axis=1)

        f_std = f_data.std(axis=1, skipna=True)
        r_std = r_data.std(axis=1, skipna=True)
        std_valid = (f_std > 1e-10) & (r_std > 1e-10) & (valid_count > 3)

        # subtraction
        f_demean = f_data.sub(f_data.mean(axis=1, skipna=True), axis=0)
        r_demean = r_data.sub(r_data.mean(axis=1, skipna=True), axis=0)

        numer = (f_demean * r_demean).sum(axis=1, skipna=True)
        denom = (f_demean.pow(2).sum(axis=1, skipna=True) *
                 r_demean.pow(2).sum(axis=1, skipna=True)).pow(0.5)
        
        ic = numer / denom
        ic = ic[std_valid]

        return ic.dropna()
    
    def stats(self) -> Dict[str, Dict]:
        if self._stats_cache is not None:
            return self._stats_cache
        
        results = {}

        for factor in self.factors:
            pivot = factor.data.pivot(
                index='timestamp', columns='symbol', values='factor'
            )

            total_cells = pivot.size
            non_nan_cells = pivot.count().sum()
            # 覆蓋率太低，說明這個因子只對極少數股票有效，或者資料缺失嚴重
            coverage = non_nan_cells / total_cells if total_cells > 0 else 0

            rank_df = pivot.rank(axis=1, pct=True)
            # 用排名變動變化來估算
            rank_diff = rank_df.diff().abs()
            # 換手率在一個多空組合中，如果一個標的排名下降，總交易量是單邊變動的兩倍(買+賣)。
            turnover = rank_diff.mean().mean() * 2 if not rank_diff.empty else 0

            # --- 優化後 (Vectorized) ---
            # 1. 計算所有股票的 Lag-1 自相關性 (一對一欄位對齊計算)
            # axis=0 代表針對每一行(時間)進行偏移，並對齊欄位計算相關性
            ac_series = pivot.corrwith(pivot.shift(1), axis=0, method='pearson')

            # 2. 處理「樣本數大於 10」的嚴謹條件
            # 計算每一對 (t, t-1) 同時不為 NaN 的數量
            valid_pair_counts = (pivot.notna() & pivot.shift(1).notna()).sum(axis=0)

            # 3. 僅保留樣本數足夠的結果並取平均
            autocorr = ac_series[valid_pair_counts > 10].mean()

            results[factor.name] = {
                'coverage': coverage,
                'turnover': turnover,
                'autocorr': autocorr
            }
        
        self._stats_cache = results
        return results
    
    def summary(self) -> str:
        ic_results = self.ic()
        stats_results = self.stats()
        corr_matrix = self.correlation() if len(self.factors) > 1 else None
        
        lines = [f"FactorAnalyzer(factors={len(self.factors)}, horizons={self.horizons})"]
        lines.append("")
        
        lines.append("IC Analysis (Spearman):")
        header = "  Factor".ljust(20) + "".join([f"{h}D".rjust(12) for h in self.horizons])
        lines.append(header)
        lines.append("  " + "-" * (18 + 12 * len(self.horizons)))
        
        for factor in self.factors:
            name = factor.name[:18].ljust(18)
            ic_vals = []
            for h in self.horizons:
                ic_data = ic_results[factor.name].get(h, {})
                ic_mean = ic_data.get('ic_mean', np.nan)
                ir = ic_data.get('ir', np.nan)
                if np.isnan(ic_mean):
                    ic_vals.append("N/A".rjust(12))
                else:
                    ic_vals.append(f"{ic_mean:.4f}".rjust(12))
            lines.append(f"  {name}" + "".join(ic_vals))
        
        lines.append("")
        lines.append("IR (IC Mean / IC Std):")
        for factor in self.factors:
            name = factor.name[:18].ljust(18)
            ir_vals = []
            for h in self.horizons:
                ic_data = ic_results[factor.name].get(h, {})
                ir = ic_data.get('ir', np.nan)
                if np.isnan(ir):
                    ir_vals.append("N/A".rjust(12))
                else:
                    ir_vals.append(f"{ir:.3f}".rjust(12))
            lines.append(f"  {name}" + "".join(ir_vals))
        
        lines.append("")
        lines.append("Factor Statistics:")
        lines.append("  Factor".ljust(20) + "Coverage".rjust(12) + "Turnover".rjust(12) + "Autocorr".rjust(12))
        lines.append("  " + "-" * 54)
        for factor in self.factors:
            name = factor.name[:18].ljust(18)
            s = stats_results[factor.name]
            lines.append(f"  {name}" + 
                        f"{s['coverage']:.2%}".rjust(12) +
                        f"{s['turnover']:.4f}".rjust(12) +
                        f"{s['autocorr']:.4f}".rjust(12) if not np.isnan(s['autocorr']) 
                        else f"  {name}" + f"{s['coverage']:.2%}".rjust(12) + 
                             f"{s['turnover']:.4f}".rjust(12) + "N/A".rjust(12))
        
        if corr_matrix is not None and not corr_matrix.empty:
            lines.append("")
            lines.append("Correlation Matrix:")
            corr_str = corr_matrix.to_string(float_format=lambda x: f'{x:.4f}')
            for line in corr_str.split('\n'):
                lines.append(f"  {line}")
        
        return "\n".join(lines)
    
    def print_summary(self) -> 'FactorAnalyzer':
        print(self.summary())
        return self
    
    def __repr__(self) -> str:
        factor_names = [f.name for f in self.factors]
        return f"FactorAnalyzer(factors={factor_names}, horizons={self.horizons})"


def analyze(factors: Union['Factor', List['Factor']], 
            price: 'Factor',
            horizons: Optional[List[int]] = None) -> FactorAnalyzer:
    """Create FactorAnalyzer for multi-factor analysis.
    
    Parameters
    ----------
    factors : Factor or List[Factor]
        Factor(s) to analyze
    price : Factor
        Price Factor for computing forward returns
    horizons : List[int], optional
        Holding periods to analyze, default [1, 7, 30]
    
    Returns
    -------
    FactorAnalyzer
        Analyzer instance with ic(), stats(), correlation(), print_summary()
    
    Examples
    --------
    >>> report = analyze([alpha1, alpha2], price=close)
    >>> report.print_summary()
    >>> corr = report.correlation()
    >>> ic = report.ic()
    """
    factor_list = factors if isinstance(factors, list) else [factors]
    return FactorAnalyzer(factor_list, price, horizons)


