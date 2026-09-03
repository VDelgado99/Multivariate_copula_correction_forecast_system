# models/copula.py
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from scipy import stats
from scipy.stats import norm
from scipy.optimize import root_scalar
from scipy.integrate import quad


class Copula:

    def __init__(self, copula_type: str = 'gaussian'):
        self.copula_type = copula_type.lower()
        self.variable_names = None
        self.is_fitted = False
        
        self.residuals_train = None
        self.predictions_train = None
        
        self.residual_means = {}
        self.residual_stds = {}
        self.prediction_means = {}
        self.prediction_stds = {}
        
        self.marginal_cdfs = {}
        self.marginal_ppfs = {}
        
        self.correlation_matrix = None
        self.covariance_matrix = None
        self.inv_covariance = None
        self.theta_matrix = None
        
        self.pred_indices = {}
        self.resid_indices = {}
        
        self.copula_params = {}
        self.pair_correlations = {}

    def _empirical_cdf(self, data: np.ndarray):
        sorted_data = np.sort(data)
        n = len(sorted_data)
        def cdf(x):
            if isinstance(x, (int, float)):
                return np.searchsorted(sorted_data, x, side='right') / n
            else:
                x = np.asarray(x)
                if x.ndim == 0:
                    return np.searchsorted(sorted_data, float(x), side='right') / n
                result = np.zeros(len(x))
                for i, val in enumerate(x):
                    result[i] = np.searchsorted(sorted_data, float(val), side='right') / n
                return result
        return cdf

    def _empirical_ppf(self, data: np.ndarray):
        sorted_data = np.sort(data)
        n = len(sorted_data)
        def ppf(u):
            if isinstance(u, (int, float)):
                u = np.clip(u, 1e-10, 1 - 1e-10)
                idx = int(u * n)
                idx = np.clip(idx, 0, n - 1)
                return sorted_data[idx]
            else:
                u = np.asarray(u)
                if u.ndim == 0:
                    u = np.clip(float(u), 1e-10, 1 - 1e-10)
                    idx = int(u * n)
                    idx = np.clip(idx, 0, n - 1)
                    return sorted_data[idx]
                u = np.clip(u, 1e-10, 1 - 1e-10)
                idx = (u * n).astype(int)
                idx = np.clip(idx, 0, n - 1)
                return sorted_data[idx]
        return ppf

    
    def _tau_to_theta_gaussian(self, tau: float) -> float:
        tau = np.clip(tau, -0.999, 0.999)
        return np.sin(np.pi * tau / 2)
    
    def _tau_to_theta_clayton(self, tau: float) -> float:
        tau = np.clip(tau, 0.001, 0.999)
        return max(2 * tau / (1 - tau + 1e-10), 0.01)
    
    def _tau_to_theta_gumbel(self, tau: float) -> float:
        tau = np.clip(tau, 0.001, 0.999)
        return max(1 / (1 - tau + 1e-10), 1.01)
    
    def _tau_to_theta_frank(self, tau: float) -> float:
        tau = np.clip(tau, -0.999, 0.999)
        if abs(tau) < 0.01:
            return tau * 5
        
        def frank_tau(theta):
            if abs(theta) < 1e-10:
                return -tau
            def integrand(t):
                if abs(t) < 1e-10:
                    return 1.0
                return t / (np.exp(t) - 1)
            try:
                integral, _ = quad(integrand, 0, abs(theta), limit=100, epsabs=1e-8)
                d1 = integral / abs(theta)
            except:
                d1 = 1 / abs(theta) if abs(theta) > 10 else 0.5
            tau_calc = 1 - (4/theta) * (1 - d1)
            return tau_calc - tau
        
        try:
            if tau > 0:
                theta_guess = max(2 * tau / (1 - tau), 0.5)
                bracket = [0.1, max(50, theta_guess * 3)]
            else:
                theta_guess = min(2 * tau / (1 + tau), -0.5)
                bracket = [max(-50, theta_guess * 3), -0.1]
            sol = root_scalar(frank_tau, bracket=bracket, method='bisect', 
                            xtol=1e-8, rtol=1e-8, maxiter=100)
            if sol.converged:
                return sol.root
            else:
                return np.sign(tau) * min(abs(tau) * 10, 10)
        except (ValueError, RuntimeError):
            return np.sign(tau) * min(abs(tau) * 10, 10)

    def _kendall_to_parameter(self, tau: float) -> float:
        if self.copula_type == 'gaussian':
            return self._tau_to_theta_gaussian(tau)
        elif self.copula_type == 'clayton':
            return self._tau_to_theta_clayton(tau)
        elif self.copula_type == 'gumbel':
            return self._tau_to_theta_gumbel(tau)
        elif self.copula_type == 'frank':
            return self._tau_to_theta_frank(tau)
        else:
            raise ValueError(f"Unknown copula type: {self.copula_type}")

    
    def _conditional_expectation_frank(self, target_idx: int, other_idx: int,
                                       u_other: np.ndarray, theta: float) -> np.ndarray:
        if abs(theta) < 1e-6:
            return u_other.copy()
        
        n_points = len(u_other)
        result = np.zeros(n_points)
        
        def frank_density(u_val, v, theta):
            v = np.clip(v, 1e-10, 1-1e-10)
            u_val = np.clip(u_val, 1e-10, 1-1e-10)
            exp_theta = np.exp(-theta)
            exp_theta_u = np.exp(-theta * u_val)
            exp_theta_v = np.exp(-theta * v)
            num = theta * (1 - exp_theta) * np.exp(-theta * (u_val + v))
            denom = (1 - exp_theta - (1 - exp_theta_u) * (1 - exp_theta_v))**2
            return num / (denom + 1e-10)
        
        for i, u_val in enumerate(u_other):
            u_val = np.clip(u_val, 1e-10, 1-1e-10)
            try:
                num, _ = quad(lambda v: v * frank_density(u_val, v, theta), 0, 1, limit=100)
                den, _ = quad(lambda v: frank_density(u_val, v, theta), 0, 1, limit=100)
                result[i] = num / (den + 1e-10) if den > 1e-10 else u_val
                result[i] = np.clip(result[i], 0.01, 0.99)
            except:
                result[i] = u_val
        return result

    def _conditional_expectation_gumbel(self, target_idx: int, other_idx: int,
                                        u_other: np.ndarray, theta: float) -> np.ndarray:
        if theta < 1.01:
            return u_other.copy()
        
        n_points = len(u_other)
        result = np.zeros(n_points)
        
        def gumbel_density(u_val, v, theta):
            u_val = np.clip(u_val, 1e-10, 1-1e-10)
            v = np.clip(v, 1e-10, 1-1e-10)
            ln_u = -np.log(u_val)
            ln_v = -np.log(v)
            sum_power = ln_u**theta + ln_v**theta
            c_val = np.exp(-sum_power**(1/theta))
            factor1 = (ln_u * ln_v)**(theta - 1) / (u_val * v)
            factor2 = sum_power**(1/theta - 2)
            factor3 = theta - 1 + sum_power**(1/theta)
            return c_val * factor1 * factor2 * factor3
        
        for i, u_val in enumerate(u_other):
            u_val = np.clip(u_val, 1e-10, 1-1e-10)
            try:
                num, _ = quad(lambda v: v * gumbel_density(u_val, v, theta), 0, 1, limit=100)
                den, _ = quad(lambda v: gumbel_density(u_val, v, theta), 0, 1, limit=100)
                result[i] = num / (den + 1e-10) if den > 1e-10 else u_val
                result[i] = np.clip(result[i], 0.01, 0.99)
            except:
                result[i] = u_val
        return result

    def _conditional_expectation_clayton(self, target_idx: int, other_idx: int,
                                         u_other: np.ndarray, theta: float) -> np.ndarray:
        if theta < 0.01:
            return u_other.copy()
        u_other_clip = np.clip(u_other, 1e-10, 1-1e-10)
        conditional = u_other_clip * (1 + u_other_clip ** theta * (theta + 1) / theta) ** (-1 / (theta + 1))
        return np.clip(conditional, 0.01, 0.99)

   
    def fit(self, residuals: np.ndarray, variable_names: List[str], 
            predictions_train: Dict[str, np.ndarray]):
        self.variable_names = list(variable_names)
        self.residuals_train = residuals.copy()
        self.predictions_train = predictions_train
        n_samples, n_vars = residuals.shape
        
        print(f"\nTraining {self.copula_type.upper()} multivariate copula...")
        print(f"   Dimensions: {2*n_vars} ({n_vars} predictions + {n_vars} residuals)")
        
        for i, var in enumerate(variable_names):
            self.residual_means[var] = np.mean(residuals[:, i])
            self.residual_stds[var] = np.std(residuals[:, i]) + 1e-10
            if var in predictions_train:
                pred_vals = predictions_train[var]
                self.prediction_means[var] = np.mean(pred_vals)
                self.prediction_stds[var] = np.std(pred_vals) + 1e-10
        
        features = []
        for i, var in enumerate(variable_names):
            pred_vals = predictions_train[var][:n_samples]
            resid_vals = residuals[:, i]
            
            features.append(pred_vals)
            features.append(resid_vals)
            
            self.pred_indices[var] = i * 2
            self.resid_indices[var] = i * 2 + 1
        
        features_matrix = np.column_stack(features)
        
        u_matrix = np.zeros_like(features_matrix)
        for j in range(features_matrix.shape[1]):
            data = features_matrix[:, j]
            cdf = self._empirical_cdf(data)
            self.marginal_cdfs[f"dim_{j}"] = cdf
            self.marginal_ppfs[f"dim_{j}"] = self._empirical_ppf(data)
            
            for i in range(n_samples):
                u_val = cdf(data[i])
                if isinstance(u_val, np.ndarray):
                    u_val = u_val[0]
                u_matrix[i, j] = u_val
        
        if self.copula_type == 'gaussian':
            z_matrix = norm.ppf(np.clip(u_matrix, 1e-10, 1-1e-10))
            z_matrix = np.clip(z_matrix, -5, 5)
            
            self.covariance_matrix = np.cov(z_matrix.T)
            self.correlation_matrix = np.corrcoef(z_matrix.T)
            self.inv_covariance = np.linalg.pinv(self.covariance_matrix + 1e-6 * np.eye(2*n_vars))
            
            print(f"\nLearned correlations:")
            for var in variable_names:
                pred_idx = self.pred_indices[var]
                resid_idx = self.resid_indices[var]
                corr = self.correlation_matrix[pred_idx, resid_idx]
                print(f"  {var}: ρ(ŷ, r) = {corr:.4f}")
        
        else:
            # Frank, Gumbel, Clayton
            n_dims = 2 * n_vars
            tau_matrix = np.zeros((n_dims, n_dims))
            
            for i in range(n_dims):
                for j in range(i+1, n_dims):
                    tau, _ = stats.kendalltau(u_matrix[:, i], u_matrix[:, j])
                    tau_matrix[i, j] = float(np.nan_to_num(tau, nan=0.0))
                    tau_matrix[j, i] = tau_matrix[i, j]
            
            theta_matrix = np.eye(n_dims)
            for i in range(n_dims):
                for j in range(i+1, n_dims):
                    theta = self._kendall_to_parameter(tau_matrix[i, j])
                    theta_matrix[i, j] = theta
                    theta_matrix[j, i] = theta
            
            self.theta_matrix = theta_matrix

            self.correlation_matrix = theta_matrix
            self.covariance_matrix = theta_matrix
            self.inv_covariance = np.linalg.pinv(theta_matrix + 1e-6 * np.eye(n_dims))
            
            print(f"\nLearned parameters for {self.copula_type.upper()}:")
            for var in variable_names:
                pred_idx = self.pred_indices[var]
                resid_idx = self.resid_indices[var]
                theta = self.theta_matrix[pred_idx, resid_idx]
                tau = tau_matrix[pred_idx, resid_idx]
                print(f"  {var}: τ(ŷ, r)={tau:.4f} → θ={theta:.4f}")
        
        self.is_fitted = True
        print(f"Copula fitted with {2*n_vars} dimensions")

    
    def _estimate_residual(self, var_name: str, predictions_dict: Dict) -> np.ndarray:
        pred = predictions_dict.get(var_name)
        if pred is None:
            return np.zeros(1)
        
        n_points = len(pred)
        
        pred_idx = self.pred_indices[var_name]
        resid_idx = self.resid_indices[var_name]

        corr = self.correlation_matrix[pred_idx, resid_idx] if self.correlation_matrix is not None else 0
        
        pred_mean = self.prediction_means.get(var_name, np.mean(pred))
        pred_std = self.prediction_stds.get(var_name, np.std(pred) + 1e-10)
        resid_mean = self.residual_means.get(var_name, 0)
        resid_std = self.residual_stds.get(var_name, 1)
        
        if pred_std > 1e-10:
            pred_norm = (pred - pred_mean) / pred_std
            return resid_mean + corr * pred_norm * resid_std
        else:
            return np.full(n_points, resid_mean)

    
    def correct_predictions(self, predictions_dict: Dict[str, np.ndarray], 
                           target_var: str, correction_strength: float = 0.1) -> np.ndarray:

        if not self.is_fitted:
            raise ValueError("Copula not fitted yet")
        
        target_pred = predictions_dict.get(target_var)
        if target_pred is None:
            return None
        
        n_points = len(target_pred)
        n_vars = len(self.variable_names)
        
        print(f"{target_var}: usando cópula {self.copula_type.upper()} multivariante")
        
        given_indices = []
        given_values = []
        
        for var in self.variable_names:
            pred_idx = self.pred_indices[var]
            given_indices.append(pred_idx)
            pred_vals = predictions_dict.get(var)
            if pred_vals is None:
                pred_vals = np.zeros(n_points)
            else:
                pred_vals = np.asarray(pred_vals).flatten()
                if len(pred_vals) != n_points:
                    if len(pred_vals) == 1:
                        pred_vals = np.full(n_points, pred_vals[0])
                    else:
                        pred_vals = pred_vals[:n_points]
                        if len(pred_vals) < n_points:
                            pred_vals = np.pad(pred_vals, (0, n_points - len(pred_vals)), 'edge')
            given_values.append(pred_vals)
            
            if var != target_var:
                resid_idx = self.resid_indices[var]
                given_indices.append(resid_idx)
                resid_est = self._estimate_residual(var, predictions_dict)
                resid_est = np.asarray(resid_est).flatten()
                if len(resid_est) != n_points:
                    if len(resid_est) == 1:
                        resid_est = np.full(n_points, resid_est[0])
                    else:
                        resid_est = resid_est[:n_points]
                        if len(resid_est) < n_points:
                            resid_est = np.pad(resid_est, (0, n_points - len(resid_est)), 'edge')
                given_values.append(resid_est)
        
        target_resid_idx = self.resid_indices[target_var]


        if self.copula_type == 'gaussian':
            z_given = []
            for idx, vals in zip(given_indices, given_values):
                cdf = self.marginal_cdfs.get(f"dim_{idx}")
                if cdf is None:
                    z_given.append(norm.ppf(np.clip(vals, 1e-10, 1-1e-10)))
                else:
                    u = np.array([cdf(float(vals[i])) for i in range(len(vals))])
                    u = np.clip(u, 1e-10, 1-1e-10)
                    z_given.append(norm.ppf(u))
            
            z_given = np.column_stack(z_given)
            
            cov_to = self.covariance_matrix[target_resid_idx, given_indices]
            cov_oo = self.covariance_matrix[np.ix_(given_indices, given_indices)]
            inv_cov_oo = np.linalg.pinv(cov_oo + 1e-6 * np.eye(len(given_indices)))
            
            z_cond = z_given @ inv_cov_oo @ cov_to.T
            u_cond = norm.cdf(z_cond)
            
            ppf = self.marginal_ppfs.get(f"dim_{target_resid_idx}")
            if ppf is None:
                r_cond = u_cond * 2 - 1
            else:
                r_cond = np.array([float(ppf(float(u_cond[i]))) for i in range(len(u_cond))])
        
        else:
            other_vars = [v for v in self.variable_names if v != target_var]
            
            if other_vars:
                u_others = []
                weights = []
                
                for var in other_vars:
                    resid = self._estimate_residual(var, predictions_dict)
                    resid = np.asarray(resid).flatten()
                    if len(resid) != n_points:
                        if len(resid) == 1:
                            resid = np.full(n_points, resid[0])
                        else:
                            resid = resid[:n_points]
                            if len(resid) < n_points:
                                resid = np.pad(resid, (0, n_points - len(resid)), 'edge')
                    
                    cdf = self.marginal_cdfs.get(f"dim_{self.resid_indices[var]}")
                    if cdf is None:
                        u = np.clip((resid + 1) / 2, 1e-10, 1-1e-10)
                    else:
                        u = np.array([float(cdf(float(resid[i]))) for i in range(len(resid))])
                    u = np.clip(u, 1e-10, 1-1e-10)
                    u_others.append(u)
                    
                    theta_val = self.theta_matrix[target_resid_idx, self.resid_indices[var]] if self.theta_matrix is not None else 0
                    weights.append(abs(theta_val))
                
                if sum(weights) > 0:
                    weights = np.array(weights) / sum(weights)
                    u_cond = np.zeros(n_points)
                    for i, var in enumerate(other_vars):
                        theta = self.theta_matrix[target_resid_idx, self.resid_indices[var]] if self.theta_matrix is not None else 0
                        u_other = u_others[i]
                        
                        if self.copula_type == 'frank':
                            u_cond_i = self._conditional_expectation_frank(
                                target_resid_idx, self.resid_indices[var], u_other, theta
                            )
                        elif self.copula_type == 'gumbel':
                            u_cond_i = self._conditional_expectation_gumbel(
                                target_resid_idx, self.resid_indices[var], u_other, theta
                            )
                        elif self.copula_type == 'clayton':
                            u_cond_i = self._conditional_expectation_clayton(
                                target_resid_idx, self.resid_indices[var], u_other, theta
                            )
                        else:
                            u_cond_i = u_other
                        
                        u_cond += weights[i] * u_cond_i
                else:
                    u_cond = np.mean(u_others, axis=0)
            else:
                u_cond = np.full(n_points, 0.5)
            
            ppf = self.marginal_ppfs.get(f"dim_{target_resid_idx}")
            if ppf is None:
                r_cond = u_cond * 2 - 1
            else:
                r_cond = np.array([float(ppf(float(u_cond[i]))) for i in range(len(u_cond))])
        
        r_cond = np.asarray(r_cond).flatten()
        if len(r_cond) != n_points:
            if len(r_cond) == 1:
                r_cond = np.full(n_points, r_cond[0])
            else:
                r_cond = r_cond[:n_points]
                if len(r_cond) < n_points:
                    r_cond = np.pad(r_cond, (0, n_points - len(r_cond)), 'edge')
        
        corrected = target_pred + correction_strength * r_cond
        
        pred_idx = self.pred_indices[target_var]
        resid_idx = self.resid_indices[target_var]
        corr = self.correlation_matrix[pred_idx, resid_idx] if self.correlation_matrix is not None else 0
        
        return corrected