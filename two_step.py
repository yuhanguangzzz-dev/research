import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler

class MachineCorrectionEngine:
    def __init__(self, parametric_model, nn_model, feature_cols=None):
        self.p_model = parametric_model
        self.nn_corrector = nn_model

        for m in self.nn_corrector.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

        self.optimizer = torch.optim.LBFGS(
            self.nn_corrector.parameters(),
            lr=1.0,
            max_iter=20,
            history_size=20,
            tolerance_grad=1e-7,
            tolerance_change=1e-9,
            line_search_fn='strong_wolfe'
        )

        self.feature_cols = feature_cols if feature_cols is not None else []
        self.input_cols = ['m', 'tau'] + self.feature_cols

        self.scaler_X = MinMaxScaler(feature_range=(-1, 1))
        self.scaler_y = MinMaxScaler(feature_range=(-1, 1))

    def train_step(self, df_train, epsilon_p=None):
        if epsilon_p is None:
            m, tau, iv = df_train['m'].values, df_train['tau'].values, df_train['iv'].values
            model_name = type(self.p_model).__name__

            if model_name in ['HestonModel', 'BatesModel', 'QuantLibHestonModel']:
                S, r = df_train['S'].values, df_train['r'].values
                if model_name == 'QuantLibHestonModel':
                    q = df_train['q'].values
                    date_str = df_train['date'].iloc[0] if 'date' in df_train.columns else None
                    self.p_model.fit(m, tau, iv, S=S, r=r, q=q, date_str=date_str)
                else:
                    self.p_model.fit(m, tau, iv, S=S, r=r)
                    iv_fitted_p = self.p_model.predict(m, tau, S=S, r=r)
            else:
                self.p_model.fit(m, tau, iv)
                iv_fitted_p = self.p_model.predict(m, tau)
            epsilon_p = iv - iv_fitted_p

        X_scaled = self.scaler_X.fit_transform(df_train[self.input_cols].values)
        X = torch.FloatTensor(X_scaled)

        y_scaled = self.scaler_y.fit_transform(epsilon_p.reshape(-1, 1))
        y = torch.FloatTensor(y_scaled)

        self.nn_corrector.train()
        criterion = nn.MSELoss()

        def closure():
            self.optimizer.zero_grad()
            output = self.nn_corrector(X)
            loss = criterion(output, y)
            loss.backward()
            return loss

        for epoch in range(15):
            self.optimizer.step(closure)

    def predict(self, df_test, date_str=None):
        m, tau = df_test['m'].values, df_test['tau'].values
        model_name = type(self.p_model).__name__

        if model_name in ['HestonModel', 'BatesModel', 'QuantLibHestonModel']:
            S, r = df_test['S'].values, df_test['r'].values
            if model_name == 'QuantLibHestonModel':
                q = df_test['q'].values
                iv_p = self.p_model.predict(m, tau, S=S, r=r, q=q, date_str=date_str)
            else:
                iv_p = self.p_model.predict(m, tau, S=S, r=r)
        else:
            iv_p = self.p_model.predict(m, tau)

        X_scaled = self.scaler_X.transform(df_test[self.input_cols].values)
        X_test = torch.FloatTensor(X_scaled)

        self.nn_corrector.eval()
        with torch.no_grad():
            f_hat_scaled = self.nn_corrector(X_test).numpy()
            f_hat = self.scaler_y.inverse_transform(f_hat_scaled).flatten()

        return iv_p + f_hat