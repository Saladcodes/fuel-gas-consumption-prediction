import pandas as pd


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create engineered features for the model.
    """

    # HEADER/SUM OF FH FG FLOW
    df['HEADER/SUM OF FH FG FLOW'] = df['feature_46'] / (
            df['feature_29'] + df['feature_28'] +
            df['feature_26'] + df['feature_27'] + df['feature_25']
    )

    # FG MW
    df['FG MW'] = (
                          16.042 * df['feature_31'] +
                          30.068 * df['feature_32'] +
                          28.052 * df['feature_33'] +
                          44.094 * df['feature_35'] +
                          42.078 * df['feature_34'] +
                          58.12 * df['feature_36'] +
                          58.12 * df['feature_37'] +
                          56.104 * df['feature_38'] +
                          56.104 * df['feature_39'] +
                          56.104 * df['feature_40'] +
                          56.104 * df['feature_41'] +
                          72.146 * df['feature_42'] +
                          72.146 * df['feature_43'] +
                          86.172 * df['feature_44'] +
                          2.016 * df['feature_45']
                  ) / 100

    # FG LHV
    df['FG LHV'] = (
                           33990 * df['feature_31'] +
                           60497 * df['feature_32'] +
                           55969 * df['feature_33'] +
                           86496 * df['feature_35'] +
                           81477 * df['feature_34'] +
                           112088 * df['feature_36'] +
                           112528 * df['feature_37'] +
                           106836 * df['feature_38'] +
                           107526 * df['feature_39'] +
                           107001 * df['feature_40'] +
                           107001 * df['feature_41'] +
                           137014 * df['feature_42'] +
                           137384 * df['feature_43'] +
                           163109 * df['feature_44'] +
                           10229 * df['feature_45']
                   ) / 100

    # HEADER/SUM OF SH FG FLOW
    df['HEADER/SUM OF SH FG FLOW'] = df['feature_30'] / (
            df['feature_24'] + df['feature_23'] + df['feature_22']
    )

    # Fuel consumption features
    df['FT-690201 Fuel Consumption (F4)'] = df['feature_29'] * df['HEADER/SUM OF FH FG FLOW'] * 24 * (
                11 / df['FG MW']) ** 0.5 * df['FG LHV'] / 5750000

    df['FT-690202 Fuel Consumption (F5)'] = df['feature_28'] * df['HEADER/SUM OF FH FG FLOW'] * 24 * (
                11 / df['FG MW']) ** 0.5 * df['FG LHV'] / 5750000

    df['FT-690203 Fuel Consumption (F6)'] = (df['feature_26'] + df['feature_27']) * df[
        'HEADER/SUM OF FH FG FLOW'] * 24 * (11 / df['FG MW']) ** 0.5 * df['FG LHV'] / 5750000

    df['FT-690204 Fuel Consumption (F7)'] = df['feature_25'] * df['HEADER/SUM OF FH FG FLOW'] * 24 * (
                11 / df['FG MW']) ** 0.5 * df['FG LHV'] / 5750000

    df['FT-690621 Fuel Consumption (F8)'] = df['feature_24'] * df['HEADER/SUM OF SH FG FLOW'] * 24 * (
                11 / df['FG MW']) ** 0.5 * df['FG LHV'] / 5750000

    df['FT-690601 Fuel Consumption (F9)'] = df['feature_23'] * df['HEADER/SUM OF SH FG FLOW'] * 24 * (
                11 / df['FG MW']) ** 0.5 * df['FG LHV'] / 5750000

    df['FT-690602 Fuel Consumption (F10)'] = df['feature_22'] * df['HEADER/SUM OF SH FG FLOW'] * 24 * (
                11 / df['FG MW']) ** 0.5 * df['FG LHV'] / 5750000

    # Target
    df['Total fuel gas consumption (Target)'] = (
            df['FT-690201 Fuel Consumption (F4)'] +
            df['FT-690202 Fuel Consumption (F5)'] +
            df['FT-690203 Fuel Consumption (F6)'] +
            df['FT-690204 Fuel Consumption (F7)'] +
            df['FT-690621 Fuel Consumption (F8)'] +
            df['FT-690601 Fuel Consumption (F9)'] +
            df['FT-690602 Fuel Consumption (F10)'])

    columns_to_drop = [
        'feature_46', 'feature_29', 'feature_28', 'feature_26',
        'feature_27', 'feature_25', 'feature_31',
        'feature_32', 'feature_33',
        'feature_35', 'feature_34',
        'feature_36', 'feature_37',
        'feature_38', 'feature_39',
        'feature_40', 'feature_41',
        'feature_42', 'feature_43',
        'feature_44', 'feature_45',
        'feature_30', 'feature_24', 'feature_23', 'feature_22',
        'HEADER/SUM OF FH FG FLOW',
        'FG MW', 'FG LHV',
        'HEADER/SUM OF SH FG FLOW'
    ]

    df.drop(columns=columns_to_drop, inplace=True, errors='ignore')

    print("Columns after drop:", df.shape)
    return df

def process_timestamp(df: pd.DataFrame) -> pd.DataFrame:
    df['day'] = df['Timestamp'].dt.day
    df['month'] = df['Timestamp'].dt.month
    df['year'] = df['Timestamp'].dt.year

    df.drop('Timestamp', axis=1, inplace=True)
    return df

def rename_columns(df):
    new_column_names = [
        'XIM-76503B ROT',
        'XIM-76503B RIT',
        'XIM-76503A ROT',
        'XIM-76503A RIT',
        'XIM-76502A ROT',
        'XIM-76502A RIT',
        'XIM-76501A ROT',
        'XIM-76501A RIT',
        'XIM-76502 ROT',
        'XIM-76502 RIT',
        'XIM-76501 ROT',
        'XIM-76501 RIT',
        'Total Recycle gas flow rate',
        'FH Feed viscosity @ 40`C',
        'FH Feed viscosity @ 100`C',
        'SH Feed viscosity @ 40`C',
        'SH Feed viscosity @ 100`C',
        'SH Feed temperature',
        'FH Feed temperature',
        'SH Feed rate',
        'FH Feed rate',
        'FT-69090 Fuel Consumption (F4)',
        'FT-69090 Fuel Consumption (F5)',
        'FT-69090 Fuel Consumption (F6)',
        'FT-69090 Fuel Consumption (F7)',
        'FT-69090 Fuel Consumption (F8)',
        'FT-69090 Fuel Consumption (F9)',
        'FT-69090 Fuel Consumption (F10)',
        'day',
        'month',
        'year',
        'Total fuel gas consumption (Target)'
    ]

    print("DF columns:", len(df.columns))
    print("New names:", len(new_column_names))

    if len(df.columns) != len(new_column_names):
        raise ValueError(
            f"Column mismatch! DF has {len(df.columns)} columns, "
            f"but you provided {len(new_column_names)} names"
        )

    df.columns = new_column_names
    return df