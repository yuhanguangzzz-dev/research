import pandas as pd
import numpy as np


class DataProcessor:
    def __init__(self, df):
        self.df = df.copy()

    def process(self):
        self._calculate_mid_price()
        self._apply_standard_filters()
        self._filter_maturity_and_moneyness()
        self._identify_and_filter_otm()
        self._handle_implied_volatility()
        self._categorize_data()
        return self.df

    def _calculate_mid_price(self):
        if 'best_bid' in self.df.columns and 'best_offer' in self.df.columns:
            self.df['option_price'] = (self.df['best_bid'] + self.df['best_offer']) / 2.0

    def _apply_standard_filters(self):
        self.df = self.df[self.df['option_price'] >= 0.125]
        if 'best_bid' in self.df.columns:
            self.df = self.df[self.df['best_bid'] > 0]
        self.df = self.df[self.df['option_price'] > 0]

    def _filter_maturity_and_moneyness(self):
        self.df['m'] = self.df['St'] / self.df['strike']
        self.df = self.df[(self.df['m'] >= 0.8) & (self.df['m'] <= 1.6)]
        self.df = self.df[(self.df['calendar_maturity'] >= 20) & (self.df['calendar_maturity'] <= 240)]

    def _identify_and_filter_otm(self):
        self.df['option_type'] = np.where(self.df['c0_p1'] == 0, 'C', 'P')
        mask_otm_call = (self.df['option_type'] == 'C') & (self.df['m'] < 1.0)
        mask_otm_put = (self.df['option_type'] == 'P') & (self.df['m'] >= 1.0)
        self.df = self.df[mask_otm_call | mask_otm_put].reset_index(drop=True)

    def _handle_implied_volatility(self):
        self.df = self.df.dropna(subset=['impl_volatility'])
        self.df = self.df[self.df['impl_volatility'] > 0]
        self.df['computed_iv'] = self.df['impl_volatility'] * 100.0

    def _categorize_data(self):
        m_bins = [0.80, 0.90, 0.97, 1.03, 1.10, 1.601]
        m_labels = ['[0.80,0.90)', '[0.90,0.97)', '[0.97,1.03)', '[1.03,1.10)', '[1.10,1.60]']
        self.df['m_category'] = pd.cut(self.df['m'], bins=m_bins, labels=m_labels, right=False)

        t_bins = [20, 60, 240]
        t_labels = ['Short', 'Long']
        self.df['t_category'] = pd.cut(self.df['calendar_maturity'], bins=t_bins, labels=t_labels, right=True,
                                       include_lowest=True)

    def generate_summary_table(self):
        agg_funcs = {'computed_iv': ['count', 'mean', 'std']}
        summary = self.df.groupby(['m_category', 't_category'], observed=False).agg(agg_funcs)

        summary.columns = summary.columns.droplevel(0)
        summary = summary.unstack(level='t_category')

        summary.rename(columns={'count': 'Number', 'mean': 'Mean IV', 'std': 'Std.dev.'}, level=0, inplace=True)
        summary = summary[['Number', 'Mean IV', 'Std.dev.']]
        summary = summary.reindex(['Short', 'Long'], axis=1, level=1)

        total_row = self.df.groupby('t_category', observed=False)['computed_iv'].agg(['count', 'mean', 'std']).T

        total_formatted = {}
        for t in ['Short', 'Long']:
            total_formatted[('Number', t)] = total_row[t]['count']
            total_formatted[('Mean IV', t)] = total_row[t]['mean']
            total_formatted[('Std.dev.', t)] = total_row[t]['std']

        summary.loc['Total'] = pd.Series(total_formatted)
        summary.index.name = 'Moneyness'

        return summary.round(2)

    @staticmethod
    def split_same_day(df):
        """执行 Section 5.1 的同日插值划分：Strike 能被 10 整除的为训练集"""
        # 注意这里直接使用传入的 df，而不是 self.df
        train_idx = df[df['strike'] % 10 == 0].index
        test_idx = df[df['strike'] % 10 != 0].index
        return df.loc[train_idx], df.loc[test_idx]

if __name__ == '__main__':
    try:
        raw_df = pd.read_csv("Option.csv")
        processor = DataProcessor(raw_df)
        cleaned_df = processor.process()
        summary_table = processor.generate_summary_table()

        summary_table[('Number', 'Short')] = summary_table[('Number', 'Short')].apply(lambda x: f"{int(x):,}")
        summary_table[('Number', 'Long')] = summary_table[('Number', 'Long')].apply(lambda x: f"{int(x):,}")

        print(summary_table.to_string())
    except Exception as e:
        print(e)