import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.optimize import minimize, least_squares, newton
import QuantLib as ql

# ==========================================
# 辅助工具：Black-Scholes 基础计算 [cite: 113, 125]
# ==========================================

def bs_price(S, K, T, r, sigma, option_type='call'):
    """标准 Black-Scholes 期权定价公式 [cite: 113]"""
    if T <= 0: return max(0, S - K) if option_type == 'call' else max(0, K - S)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == 'call':
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def bs_iv(price, S, K, T, r, option_type='call'):
    """使用 Newton-Raphson 方法反推隐含波动率 [cite: 125, 159]"""
    if price <= 0: return 0.0
    try:
        # 初始值设为 0.2
        return newton(lambda x: bs_price(S, K, T, r, x, option_type) - price, 0.2, tol=1e-5)
    except:
        return 0.0


# ==========================================
# 1. Black-Scholes (BS) 模型 [cite: 105, 142]
# ==========================================

class BSModel:
    """
    基础 Black-Scholes 模型。
    在截面估计中，该模型预测一个常数的隐含波动率表面 [cite: 119, 142]。
    """

    def __init__(self):
        self.avg_iv = 0.0

    def fit(self, m, tau, iv):
        # 估计方式：计算当天所有观测期权的平均隐含波动率 
        self.avg_iv = np.mean(iv)
        return self

    def predict(self, m, tau):
        # 预测结果为平面的常数 [cite: 144]
        return np.full_like(m, self.avg_iv)


# ==========================================
# 2. Ad-hoc Black-Scholes (AHBS) 模型 [cite: 126]
# ==========================================

class AHBSModel:
    """
    从业者 Black-Scholes 模型 (Practitioner BS)。
    将 IV 建模为值度 (m) 和时间 (tau) 的二次多项式 。
    """

    def __init__(self):
        self.params = None

    def _get_X(self, m, tau):
        # 矩阵构造: [1, m, m^2, tau, tau^2, m*tau] [cite: 132, 139]
        return np.column_stack([np.ones_like(m), m, m ** 2, tau, tau ** 2, m * tau])

    def fit(self, m, tau, iv):
        X = self._get_X(m, tau)
        # 通过普通最小二乘法 (OLS) 最小化 IVMSE [cite: 135, 136]
        self.params, _, _, _ = np.linalg.lstsq(X, iv, rcond=None)
        return self

    def predict(self, m, tau):
        X = self._get_X(m, tau)
        return X @ self.params


# ==========================================
# 3. Heston 模型 (COS 方法实现) [cite: 145, 157]
# ==========================================
class HestonModel:
    def __init__(self):
        # 初始参数猜测: [v0, v_bar, kappa, sigma_v, rho]
        self.params = np.array([0.04, 0.04, 2.0, 0.3, -0.7])

    def _char_func_vec(self, u, T, r, v0, v_bar, kappa, sigma_v, rho):
        """完全向量化的特征函数计算"""
        # u: (N,), T: (M,), r: (M,) -> 利用广播机制生成 (M, N) 矩阵
        u = u[None, :]  # 形状 (1, N)
        T = T[:, None]  # 形状 (M, 1)
        r = r[:, None]  # 形状 (M, 1)

        d = np.sqrt((rho * sigma_v * u * 1j - kappa) ** 2 + sigma_v ** 2 * (u * 1j + u ** 2))
        g = (kappa - rho * sigma_v * u * 1j - d) / (kappa - rho * sigma_v * u * 1j + d)

        exp_dT = np.exp(-d * T)
        C = (kappa * v_bar / sigma_v ** 2) * (
                (kappa - rho * sigma_v * u * 1j - d) * T - 2 * np.log((1 - g * exp_dT) / (1 - g))
        )
        D = ((kappa - rho * sigma_v * u * 1j - d) / sigma_v ** 2) * ((1 - exp_dT) / (1 - g * exp_dT))
        return np.exp(C + D * v0 + u * 1j * r * T)

    def _chi_psi_vec(self, a, b, k):
        """辅助函数：计算 COS 方法中的 Payoff 积分项 V_k"""
        # k 是 (N,) 的频率数组, a, b 是标量
        c, d = 0, b  # 对于 Call，积分区间是 [0, b] (在 log-moneyness 空间)

        # 计算 chi 项
        term_exp = np.exp(d)  # e^d, 此处 d=b
        cos_kd = np.cos(k * np.pi * (d - a) / (b - a))
        sin_kd = np.sin(k * np.pi * (d - a) / (b - a))
        cos_ka = np.cos(k * np.pi * (0 - a) / (b - a))  # 0即c
        sin_ka = np.sin(k * np.pi * (0 - a) / (b - a))

        arg = (k * np.pi / (b - a))
        chi = (1.0 / (1.0 + arg ** 2)) * (
                (term_exp * cos_kd + arg * term_exp * sin_kd) - (cos_ka + arg * sin_ka)
        )

        # 计算 psi 项
        psi = np.zeros_like(k)
        psi[0] = d - 0  # k=0 的特殊情况
        psi[1:] = (sin_kd[1:] - sin_ka[1:]) * (b - a) / (k[1:] * np.pi)

        return chi, psi

    def cos_price_vec(self, S, K, T, r, v0, v_bar, kappa, sigma_v, rho, N=128):
        S, K, T, r = np.atleast_1d(S), np.atleast_1d(K), np.atleast_1d(T), np.atleast_1d(r)

        # 1. 设置截断区间 [a, b] (基于 log-moneyness)
        # 稳健做法应基于 Heston 参数计算 cumulants，这里先用较宽的范围
        a, b = -5, 5
        k = np.arange(N)
        u = k * np.pi / (b - a)
        x = np.log(S / K)

        # 2. 计算特征函数 phi (M, N)
        phi = self._char_func_vec(u, T, r, v0, v_bar, kappa, sigma_v, rho)

        # 3. 计算看涨期权的 Payoff 变换项 V_k (N,)
        chi, psi = self._chi_psi_vec(a, b, u * (b - a) / np.pi)
        Vk = (2.0 / (b - a)) * K[:, None] * (chi - psi)

        # 4. 执行级数求和 (矩阵乘法)
        # 第一项 (k=0) 权重减半
        phi[:, 0] = phi[:, 0] * 0.5

        # 实部: Re{ phi * exp(-i*u*a) * exp(i*u*x) }
        # 这里简化为 Re{ phi * exp(i*u*(x-a)) }
        term = np.exp(1j * u[None, :] * (x[:, None] - a))
        prices = np.exp(-r[:, None] * T[:, None]) * np.real(np.sum(phi * term * Vk, axis=1, keepdims=True))

        return np.maximum(prices.flatten(), 1e-6)

    def fit(self, m, tau, iv, S, r):
        S_vec = np.full_like(m, S) if np.isscalar(S) else np.asarray(S)
        r_vec = np.full_like(m, r) if np.isscalar(r) else np.asarray(r)
        K_vec = S_vec / m

        def objective(p):
            v0, v_bar, kappa, sigma_v, rho = p
            # 1. 向量化计算全天的模型价格
            p_model = self.cos_price_vec(S_vec, K_vec, tau, r_vec, v0, v_bar, kappa, sigma_v, rho)

            # 2. 将价格转为模型 IV (这是最耗时但必须的一步)
            # 如果为了提速，可以先用价格误差拟合，但最终必须用 IV 误差校准
            model_ivs = []
            for i in range(len(m)):
                # 调用你的 bs_iv 函数
                model_ivs.append(bs_iv(p_model[i], S_vec[i], K_vec[i], tau[i], r_vec[i]))

            # 3. 计算真实的 IVRMSE
            return np.mean((iv - np.array(model_ivs)) ** 2)

        res = minimize(objective, self.params, bounds=[(1e-4, 1), (1e-4, 1), (0.1, 10), (1e-4, 1), (-0.99, 0.99)],
                       options={'maxiter': 10})
        self.params = res.x
        return self

    def predict(self, m, tau, S, r):
        S_vec = np.full_like(m, S) if np.isscalar(S) else np.asarray(S)
        r_vec = np.full_like(m, r) if np.isscalar(r) else np.asarray(r)
        K_vec = S_vec / m
        v0, v_bar, kappa, sigma_v, rho = self.params

        # 【核心修复】一次性计算所有期权价格，严禁进入循环！
        prices = self.cos_price_vec(S_vec, K_vec, tau, r_vec, v0, v_bar, kappa, sigma_v, rho)

        # 反解 IV (这里的循环无法避免，但定价部分已经瞬间完成)
        preds = []
        for i in range(len(m)):
            # 这里调用您已有的 bs_iv 函数
            preds.append(bs_iv(prices[i], S_vec[i], K_vec[i], tau[i], r_vec[i]))
        return np.array(preds)
# ==========================================
# 4. Carr and Wu (CW) 模型 [cite: 167]
# ==========================================

class CWModel:
    """
    Carr and Wu 模型。
    通过求解无套利限制下的二次方程来获得 IV [cite: 170, 189]。
    """

    def __init__(self):
        self.theta = [0.04, 0.0, 0.1, 0.5, -0.5]  # [v, m_drift, w, eta, rho] [cite: 184]

    def _solve_sigma_sq(self, k, tau, v, m_drift, w, eta, rho):
        """求解公式 (7) 的二次方程 [cite: 180, 189]"""
        exp_eta = np.exp(-eta * tau)
        A = 0.25 * (exp_eta ** 2) * (w ** 2) * (tau ** 2)
        B = (1 - 2 * exp_eta * m_drift * tau - exp_eta * w * rho * np.sqrt(v) * tau)
        C = -(v + 2 * exp_eta * w * rho * np.sqrt(v) * k + (exp_eta ** 2) * (w ** 2) * (k ** 2))

        # 求解 Ax^2 + Bx + C = 0，取正根
        delta = B ** 2 - 4 * A * C
        return (-B + np.sqrt(delta)) / (2 * A)

    def fit(self, m, tau, iv):
        # 最小化公式 (8) [cite: 186, 187]
        def objective(p):
            v, m_drift, w, eta, rho = p
            k = np.log(1.0 / m)  # 相对执行价 [cite: 179]
            err = 0
            for i in range(len(m)):
                sigma_sq_pred = self._solve_sigma_sq(k[i], tau[i], v, m_drift, w, eta, rho)
                err += (iv[i] ** 2 - sigma_sq_pred) ** 2
            return err

        res = minimize(objective, self.theta)
        self.theta = res.x
        return self

    def predict(self, m, tau):
        v, m_drift, w, eta, rho = self.theta
        k = np.log(1.0 / m)
        sigma_sq = [self._solve_sigma_sq(k[i], tau[i], v, m_drift, w, eta, rho) for i in range(len(m))]
        return np.sqrt(np.maximum(0, sigma_sq))

    # ==========================================
    # 5. Bates 模型 (Heston + Jump)
    # ==========================================

class BatesModel(HestonModel):
        """
        Bates (1996/2000) 跳跃-扩散模型。
        在 Heston 随机波动率的基础上，加入泊松对数正态跳跃过程以捕捉极端左尾风险。
        继承 HestonModel 以复用 COS 方法的核心定价逻辑。
        """

        def __init__(self):
            super().__init__()
            # 参数: Heston参数 + Jump参数 [v0, v_bar, kappa, sigma_v, rho, lambda_, mu_J, sigma_J]
            # lambda_ : 每年跳跃的平均次数 (跳跃强度)
            # mu_J    : 跳跃幅度的均值 (通常为负，代表左尾暴跌)
            # sigma_J : 跳跃幅度的波动率
            self.params = [0.04, 0.04, 2.0, 0.3, -0.7, 0.1, -0.05, 0.1]

        def _char_func_bates(self, u, T, r, v0, v_bar, kappa, sigma_v, rho, lambda_, mu_J, sigma_J):
            """Bates 模型的特征函数"""
            # 1. 计算风险中性测度下的跳跃漂移补偿项 (Jump Compensator)
            omega = lambda_ * (np.exp(mu_J + 0.5 * sigma_J ** 2) - 1)

            # 2. 调用父类 Heston 的特征函数，注意将无风险利率 r 修正为 (r - omega) 以满足无套利条件
            cf_heston = super()._char_func(u, T, r - omega, v0, v_bar, kappa, sigma_v, rho)

            # 3. 计算纯跳跃过程 (Merton Jump) 的特征函数
            cf_jump = np.exp(lambda_ * T * (np.exp(1j * u * mu_J - 0.5 * (u * sigma_J) ** 2) - 1))

            # 4. 独立过程的特征函数相乘
            return cf_heston * cf_jump

        def cos_price_bates(self, S, K, T, r, v0, v_bar, kappa, sigma_v, rho, lambda_, mu_J, sigma_J, N=128):
            """复写 COS 定价逻辑以使用 Bates 特征函数"""
            x, k = np.log(S / K), np.arange(N)
            a, b = -10, 10
            u = k * np.pi / (b - a)
            cf = self._char_func_bates(u, T, r, v0, v_bar, kappa, sigma_v, rho, lambda_, mu_J, sigma_J)
            term = np.exp(1j * k * np.pi * (x - a) / (b - a))
            return S * np.real(np.sum(cf * term)) / N

        def fit(self, m, tau, iv, S, r):
            """估计 8 个结构参数：最小化隐含波动率误差 (IVMSE)"""

            def objective(p):
                v0, v_bar, kappa, sigma_v, rho, lambda_, mu_J, sigma_J = p
                err = 0
                for i in range(len(m)):
                    K = S / m[i]
                    price = self.cos_price_bates(S, K, tau[i], r, v0, v_bar, kappa, sigma_v, rho, lambda_, mu_J,
                                                 sigma_J)
                    # 使用基础的 Newton-Raphson 反解 IV
                    h_iv = bs_iv(price, S, K, tau[i], r)
                    err += (iv[i] - h_iv) ** 2
                return err / len(m)

            # 在 Heston Bounds 的基础上，增加跳跃参数的边界限制
            # lambda_ \in [0, 5], mu_J \in [-1, 1], sigma_J \in [1e-4, 1]
            bounds = [(1e-4, 1), (1e-4, 1), (0.1, 10), (1e-4, 1), (-0.99, 0.99),
                      (0.0, 5.0), (-1.0, 1.0), (1e-4, 1.0)]

            res = minimize(objective, self.params, bounds=bounds)
            self.params = res.x
            return self

        def predict(self, m, tau, S, r):
            """Bates 模型的预测逻辑"""
            v0, v_bar, kappa, sigma_v, rho, lambda_, mu_J, sigma_J = self.params
            preds = []
            for i in range(len(m)):
                K = S / m[i]
                price = self.cos_price_bates(S, K, tau[i], r, v0, v_bar, kappa, sigma_v, rho, lambda_, mu_J, sigma_J)
                preds.append(bs_iv(price, S, K, tau[i], r))
            return np.array(preds)


class QuantLibHestonModel:
    def __init__(self):
        self.params = [0.04, 2.0, 0.04, 0.3, -0.7]

    def _setup_model(self, S, r, q, v0, kappa, theta, sigma, rho, val_date):
        ql.Settings.instance().evaluationDate = val_date
        quote = ql.QuoteHandle(ql.SimpleQuote(S))
        rf_ts = ql.YieldTermStructureHandle(ql.FlatForward(val_date, r, ql.Actual365Fixed()))
        div_ts = ql.YieldTermStructureHandle(ql.FlatForward(val_date, q, ql.Actual365Fixed()))
        process = ql.HestonProcess(rf_ts, div_ts, quote, v0, kappa, theta, sigma, rho)
        model = ql.HestonModel(process)
        engine = ql.AnalyticHestonEngine(model)
        return model, engine, rf_ts, div_ts

    def fit(self, m, tau, iv, S, r, q, date_str):
        dt = pd.to_datetime(date_str)
        val_date = ql.Date(dt.day, dt.month, dt.year)
        ql.Settings.instance().evaluationDate = val_date

        S_val = float(S[0] if not np.isscalar(S) else S)
        r_val = float(r[0] if not np.isscalar(r) else r)
        q_val = float(q[0] if not np.isscalar(q) else q)

        iv_clean = np.where(iv > 1.0, iv / 100.0, iv)
        atm_idx = np.argmin(np.abs(m - 1.0))
        v0_init = float(iv_clean[atm_idx] ** 2)

        try:
            err_type = ql.CalibrationHelper.ImpliedVolError
        except AttributeError:
            err_type = ql.BlackCalibrationHelper.ImpliedVolError

        seeds = [
            [v0_init, 2.0, v0_init, 0.4, -0.7],
            [v0_init, 1.0, v0_init, 1.2, -0.95]
        ]

        best_params = None
        min_rmse = float('inf')

        for start in seeds:
            model, engine, rf_ts, div_ts = self._setup_model(S_val, r_val, q_val, *start, val_date)
            helpers = []
            for i in range(len(m)):
                K = float(S_val / m[i])
                helper = ql.HestonModelHelper(
                    ql.Period(max(1, int(tau[i] * 365)), ql.Days), ql.NullCalendar(),
                    S_val, K, ql.QuoteHandle(ql.SimpleQuote(float(iv_clean[i]))),
                    rf_ts, div_ts, err_type
                )
                helper.setPricingEngine(engine)
                helpers.append(helper)

            lm = ql.LevenbergMarquardt(1e-8, 1e-8, 1e-8)
            model.calibrate(helpers, lm, ql.EndCriteria(500, 100, 1e-8, 1e-8, 1e-8))

            # 核心修复：手动计算该种子下的校准均方误差
            # 只有通过 helper.calibrationError() 才能获取每个点的残差
            current_rmse = np.sqrt(np.mean([h.calibrationError() ** 2 for h in helpers]))

            if current_rmse < min_rmse:
                min_rmse = current_rmse
                best_params = [model.v0(), model.kappa(), model.theta(), model.sigma(), model.rho()]

        self.params = best_params
        return self

    def predict(self, m, tau, S, r, q, date_str):
        dt = pd.to_datetime(date_str)
        val_date = ql.Date(dt.day, dt.month, dt.year)
        ql.Settings.instance().evaluationDate = val_date

        S_val = float(S[0] if not np.isscalar(S) else S)
        r_val = float(r[0] if not np.isscalar(r) else r)
        q_val = float(q[0] if not np.isscalar(q) else q)

        model, engine, rf_ts, div_ts = self._setup_model(S_val, r_val, q_val, *self.params, val_date)

        quote = ql.QuoteHandle(ql.SimpleQuote(S_val))
        dummy_vol = ql.BlackVolTermStructureHandle(
            ql.BlackConstantVol(val_date, ql.NullCalendar(), 0.20, ql.Actual365Fixed()))
        bs_process = ql.BlackScholesMertonProcess(quote, div_ts, rf_ts, dummy_vol)

        preds = []
        for i in range(len(m)):
            K = float(S_val / m[i])
            exercise_date = val_date + max(1, int(tau[i] * 365))
            option_type = ql.Option.Put if S_val >= K else ql.Option.Call
            try:
                payoff = ql.PlainVanillaPayoff(option_type, K)
                exercise = ql.EuropeanExercise(exercise_date)
                option = ql.EuropeanOption(payoff, exercise)
                option.setPricingEngine(engine)
                price = option.NPV()
                iv_pred = option.impliedVolatility(price, bs_process, 1e-4, 100, 1e-7, 4.0)
                preds.append(iv_pred)
            except:
                preds.append(np.nan)

        preds = np.array(preds)
        if np.isnan(preds).any():
            m_val = np.nanmean(preds) if not np.isnan(preds).all() else 0.20
            preds = np.where(np.isnan(preds), m_val, preds)
        return preds