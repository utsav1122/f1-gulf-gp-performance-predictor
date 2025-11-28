"""
Formula 1 Constructor Performance Predictor
Compares Red Bull (Max Verstappen) vs McLaren (Lando Norris/Oscar Piastri)
at Qatar and Abu Dhabi GP tracks using Gradient Boosting
"""

import fastf1
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error
import warnings
import os
warnings.filterwarnings('ignore')

# Enable caching for faster data retrieval
cache_dir = './cache'
os.makedirs(cache_dir, exist_ok=True)
fastf1.Cache.enable_cache(cache_dir)



def fetch_track_data(year, track_name, sessions=['Q']):
    """
    Fetch F1 data for a specific track and year
    Filters for Red Bull and McLaren teams only
    
    Args:
        year: Year of the race
        track_name: Name of the track (e.g., 'Qatar', 'Abu Dhabi')
        sessions: List of sessions to fetch (e.g., ['FP1', 'FP2', 'FP3', 'Q'])
    
    Returns:
        DataFrame with lap data
    """
    all_laps_data = []
    
    # Target teams and drivers
    target_teams = ['Red Bull Racing', 'Red Bull', 'McLaren']
    target_drivers = {
        'VER': 'Max Verstappen',
        'NOR': 'Lando Norris',
        'PIA': 'Oscar Piastri'
    }
    
    for session_type in sessions:
        try:
            print(f"Fetching {session_type} data for {track_name} GP {year}...")
            session = fastf1.get_session(year, track_name, session_type)
            session.load()
            
            # Get lap data
            laps = session.laps
            
            # Get weather data
            weather = session.weather_data
            
            # Get driver info to identify drivers
            driver_info = session.drivers
            
            for driver in session.drivers:
                driver_laps = laps.pick_driver(driver)
                if len(driver_laps) > 0:
                    # Get driver abbreviation and team
                    try:
                        driver_info_item = session.get_driver(driver)
                        driver_abbr = driver_info_item.get('Abbreviation', driver)
                        team = driver_laps.iloc[0]['Team']
                        
                        # Filter for Red Bull and McLaren only
                        if team not in target_teams:
                            continue
                        
                        # Get driver name
                        try:
                            driver_name = driver_info_item.get('FullName', driver_abbr)
                            if driver_abbr == 'VER': driver_name = 'Max Verstappen'
                            elif driver_abbr == 'NOR': driver_name = 'Lando Norris'
                            elif driver_abbr == 'PIA': driver_name = 'Oscar Piastri'
                        except:
                            driver_name = target_drivers.get(driver_abbr, driver_abbr)
                        
                        # Merge weather data
                        # Ensure both have compatible time columns for merge_asof
                        # LapStartTime is usually a Timedelta from session start, same as weather Time
                        
                        for lap_num, lap in driver_laps.iterrows():
                            try:
                                # Find weather at start of lap
                                lap_start_time = lap['LapStartTime']
                                weather_row = weather.iloc[weather['Time'].searchsorted(lap_start_time) - 1] if not weather.empty else pd.Series()
                                
                                # Get telemetry for this lap (optional, can be slow for all laps)
                                # For speed, we might skip full telemetry if we have enough other features
                                # But let's keep basic stats if available in 'lap' object
                                
                                lap_data = {
                                    'Year': year,
                                    'Track': track_name,
                                    'Session': session_type,
                                    'Driver': driver,
                                    'DriverName': driver_name,
                                    'DriverAbbr': driver_abbr,
                                    'Team': team,
                                    'LapTime': lap['LapTime'].total_seconds() if pd.notna(lap['LapTime']) else None,
                                    'Sector1Time': lap['Sector1Time'].total_seconds() if pd.notna(lap['Sector1Time']) else None,
                                    'Sector2Time': lap['Sector2Time'].total_seconds() if pd.notna(lap['Sector2Time']) else None,
                                    'Sector3Time': lap['Sector3Time'].total_seconds() if pd.notna(lap['Sector3Time']) else None,
                                    'SpeedI1': lap['SpeedI1'],
                                    'SpeedI2': lap['SpeedI2'],
                                    'SpeedFL': lap['SpeedFL'],
                                    'SpeedST': lap['SpeedST'],
                                    'Compound': lap['Compound'],
                                    'TyreLife': lap['TyreLife'],
                                    'FreshTyre': 1 if lap['FreshTyre'] else 0,
                                    'TrackTemp': weather_row.get('TrackTemp', None),
                                    'AirTemp': weather_row.get('AirTemp', None),
                                    'Humidity': weather_row.get('Humidity', None),
                                    'Rainfall': 1 if weather_row.get('Rainfall', False) else 0,
                                }
                                all_laps_data.append(lap_data)
                            except Exception as e:
                                continue
                    except Exception as e:
                        continue
        except Exception as e:
            print(f"Error fetching {session_type} for {track_name} {year}: {str(e)}")
            continue
            
    df = pd.DataFrame(all_laps_data)
    return df



def fetch_all_events(years, limit=None, target_tracks=None):
    """
    Fetch data for all events in the given years
    
    Args:
    Args:
        years: List of years to fetch
        limit: Max number of events to fetch (for testing)
        target_tracks: List of track names to filter for (optional)
    """
    all_data = []
    count = 0
    for year in years:
        try:
            schedule = fastf1.get_event_schedule(year)
            # Filter out testing sessions if needed, usually they are Round 0
            races = schedule[schedule['RoundNumber'] > 0]
            
            for _, event in races.iterrows():
                if limit and count >= limit:
                    break
                    
                track_name = event['EventName']
                
                # Filter for target tracks if specified
                if target_tracks:
                    is_target = False
                    for target in target_tracks:
                        if target in track_name:
                            is_target = True
                            break
                    if not is_target:
                        continue
                # Skip if future event (no data)
                if event['EventDate'] > pd.Timestamp.now():
                    continue
                    
                print(f"Processing {track_name} ({year})...")
                # Fetch FP1, FP2, FP3, Q
                # Note: Sprint weekends have different structure, but get_session handles 'FP1' etc.
                # If a session doesn't exist (e.g. FP3 on sprint weekend), it will throw/skip
                data = fetch_track_data(year, track_name, sessions=['FP1', 'FP2', 'FP3', 'Q'])
                if not data.empty:
                    all_data.append(data)
                
                count += 1
                
            if limit and count >= limit:
                break
        except Exception as e:
            print(f"Error processing year {year}: {str(e)}")
            
    if all_data:
        return pd.concat(all_data, ignore_index=True)
    return pd.DataFrame()




def create_features(df):
    """
    Create features for machine learning model
    
    Args:
        df: DataFrame with lap data
    
    Returns:
        DataFrame with engineered features
    """
    # Remove rows with missing critical data
    df = df.dropna(subset=['LapTime', 'Team'])
    
    # Encode Compound
    le_compound = LabelEncoder()
    # Fill missing compounds with 'UNKNOWN'
    df['Compound'] = df['Compound'].fillna('UNKNOWN')
    df['CompoundEncoded'] = le_compound.fit_transform(df['Compound'])
    
    # Calculate team performance metrics per track and session
    # We group by Track and Team (and maybe Session if we want session-specific stats, 
    # but for prediction we might want overall track performance)
    # Let's aggregate by Track and Team to get general performance on that track
    
    team_stats = df.groupby(['Track', 'Team']).agg({
        'LapTime': ['mean', 'std', 'min'],
        'SpeedI1': 'mean',
        'SpeedI2': 'mean',
        'SpeedFL': 'mean',
        'SpeedST': 'mean',
        'Sector1Time': 'mean',
        'Sector2Time': 'mean',
        'Sector3Time': 'mean',
        'TrackTemp': 'mean',
        'AirTemp': 'mean',
        'Humidity': 'mean',
        'Rainfall': 'max', # If it rained at all
    }).reset_index()
    
    team_stats.columns = ['Track', 'Team', 'AvgLapTime', 'StdLapTime', 'BestLapTime', 
                          'AvgSpeedI1', 'AvgSpeedI2', 'AvgSpeedFL', 'AvgSpeedST',
                          'AvgSector1', 'AvgSector2', 'AvgSector3',
                          'AvgTrackTemp', 'AvgAirTemp', 'AvgHumidity', 'MaxRainfall']
    
    # Merge back to original dataframe
    df = df.merge(team_stats, on=['Track', 'Team'], how='left')
    
    # Create relative performance features
    track_best = df.groupby('Track')['LapTime'].min()
    df['TimeFromBest'] = df.apply(lambda x: x['LapTime'] - track_best[x['Track']], axis=1)
    df['TimeFromTeamAvg'] = df['LapTime'] - df['AvgLapTime']
    
    # Create target variable: best performing team per track (based on average lap time in Qualifying if available, else overall)
    # Ideally we want to predict who wins (or is fastest) in Qualifying/Race. 
    # Let's define "Best Team" as the one with the fastest SINGLE lap in the dataset for that track (usually Q3 lap)
    
    track_best_team = df.loc[df.groupby('Track')['LapTime'].idxmin()][['Track', 'Team']]
    best_teams_dict = dict(zip(track_best_team['Track'], track_best_team['Team']))
    
    df['IsBestTeam'] = df.apply(lambda x: best_teams_dict.get(x['Track']) == x['Team'], axis=1)
    
    return df, le_compound


def prepare_model_data(df):
    """
    Prepare data for machine learning model
    
    Args:
        df: DataFrame with features
    
    Returns:
        X (features), y (target), feature_names
    """
    # Select features
    feature_cols = [
        'AvgLapTime', 'StdLapTime', 'BestLapTime',
        'AvgSpeedI1', 'AvgSpeedI2', 'AvgSpeedFL', 'AvgSpeedST',
        'AvgSector1', 'AvgSector2', 'AvgSector3',
        'TimeFromBest', 'TimeFromTeamAvg',
        'AvgTrackTemp', 'AvgAirTemp', 'AvgHumidity', 'MaxRainfall',
        'CompoundEncoded', 'TyreLife', 'FreshTyre'
    ]
    
    # Encode categorical variables
    le_track = LabelEncoder()
    le_team = LabelEncoder()
    
    df['TrackEncoded'] = le_track.fit_transform(df['Track'])
    df['TeamEncoded'] = le_team.fit_transform(df['Team'])
    
    feature_cols.extend(['TrackEncoded', 'TeamEncoded'])
    
    # Prepare X and y
    # Fill NaNs (e.g. missing weather data)
    X = df[feature_cols].fillna(0)
    y = df['IsBestTeam'].astype(int)
    
    return X, y, feature_cols, le_track, le_team


def train_model(X, y):
    """
    Train a Gradient Boosting model
    
    Args:
        X: Features
        y: Target variable
    
    Returns:
        Trained model
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train Gradient Boosting Classifier
    model = GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nModel Accuracy: {accuracy:.2%}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    return model



def predict_constructor_performance(model, track_name, le_track, le_team, le_compound, df):
    """
    Predict which constructor performs best at a given track
    Compares Red Bull vs McLaren
    
    Args:
        model: Trained model
        track_name: Name of the track
        le_track: Label encoder for tracks
        le_team: Label encoder for teams
        le_compound: Label encoder for compounds
        df: Original dataframe
    
    Returns:
        Predictions for Red Bull and McLaren
    """
    # Filter for Red Bull and McLaren only
    target_teams = ['Red Bull Racing', 'Red Bull', 'McLaren']
    track_data = df[(df['Track'] == track_name) & (df['Team'].isin(target_teams))]
    
    if track_data.empty:
        print(f"No data available for {track_name}")
        return None
    
    # Prepare features for each team
    feature_cols = [
        'AvgLapTime', 'StdLapTime', 'BestLapTime',
        'AvgSpeedI1', 'AvgSpeedI2', 'AvgSpeedFL', 'AvgSpeedST',
        'AvgSector1', 'AvgSector2', 'AvgSector3',
        'TimeFromBest', 'TimeFromTeamAvg',
        'AvgTrackTemp', 'AvgAirTemp', 'AvgHumidity', 'MaxRainfall',
        'CompoundEncoded', 'TyreLife', 'FreshTyre',
        'TrackEncoded', 'TeamEncoded'
    ]
    
    predictions = []
    
    # Get unique teams (should be Red Bull and McLaren)
    teams = track_data['Team'].unique()
    
    for team in teams:
        team_data = track_data[track_data['Team'] == team]
        if not team_data.empty:
            # Use average features for the team
            # For compound/tyre stats, we'll take the mode or mean, or just the most common configuration
            # For simplicity, let's take the mean of the numeric columns
            team_features = team_data[feature_cols].mean().values.reshape(1, -1)
            
            # Predict
            prob = model.predict_proba(team_features)[0]
            score = model.predict(team_features)[0]
            
            # Get driver info
            drivers = team_data['DriverName'].unique() if 'DriverName' in team_data.columns else ['Unknown']
            driver_list = ', '.join(drivers)
            
            predictions.append({
                'Team': team,
                'Drivers': driver_list,
                'IsBestPredicted': bool(score),
                'Probability': prob[1] if len(prob) > 1 else prob[0],
                'AvgLapTime': team_data['AvgLapTime'].iloc[0],
                'BestLapTime': team_data['BestLapTime'].iloc[0],
                'AvgSector1': team_data['AvgSector1'].iloc[0] if 'AvgSector1' in team_data.columns else None,
                'AvgSector2': team_data['AvgSector2'].iloc[0] if 'AvgSector2' in team_data.columns else None,
                'AvgSector3': team_data['AvgSector3'].iloc[0] if 'AvgSector3' in team_data.columns else None,
            })
    
    predictions_df = pd.DataFrame(predictions)
    predictions_df = predictions_df.sort_values('Probability', ascending=False)
    
    return predictions_df


def main():
    """
    Main function to run the F1 constructor predictor
    Compares Red Bull (Max Verstappen) vs McLaren (Lando Norris/Oscar Piastri)
    """
    print("=" * 70)
    print("Formula 1 Constructor Performance Predictor")
    print("Red Bull (Max Verstappen) vs McLaren (Lando Norris/Oscar Piastri)")
    print("Predicting performance at Qatar and Abu Dhabi GP tracks")
    print("=" * 70)
    

    # Years to fetch data for
    # Using 2021-2025 to get all Qatar (2021, 2023) and Abu Dhabi races
    years = [2021, 2022, 2023, 2024, 2025]
    
    # Target tracks to train on
    target_tracks = ['Qatar', 'Abu Dhabi']

    print(f"\nFetching data for {target_tracks} events in {years}...")
    # Fetch all events (this may take some time)
    all_data = fetch_all_events(years, target_tracks=target_tracks)
    
    if all_data.empty:
        print("\nError: Could not fetch data. Please check:")
        print("1. Internet connection")
        print("2. Years contain valid F1 races")
        return
    
    print(f"\nTotal data points collected: {len(all_data)}")
    
    # Show data summary
    if not all_data.empty:
        print("\nTeams found in data:")
        print(all_data['Team'].value_counts())
        if 'DriverName' in all_data.columns:
            print("\nDrivers found in data:")
            print(all_data['DriverName'].value_counts())
    
    # Create features
    print("\nCreating features...")
    df_features, le_compound = create_features(all_data)
    
    # Prepare model data
    print("\nPreparing model data...")
    X, y, feature_cols, le_track, le_team = prepare_model_data(df_features)
    
    print(f"Features shape: {X.shape}")
    print(f"Target distribution:\n{y.value_counts()}")
    
    # Train model
    print("\nTraining model...")
    model = train_model(X, y)
    
    # Make predictions
    print("\n" + "=" * 70)
    print("HEAD-TO-HEAD PREDICTIONS")
    print("=" * 70)
    
    # Predict for Qatar and Abu Dhabi specifically
    # Note: If these tracks weren't in the training data (e.g. 2024 Qatar hasn't happened yet when running this in early 2024),
    # we might have issues. But 2023 Qatar happened.
    # If a track is not in the encoder, it will fail.
    # We should check if the track is in the encoder classes.
    
    target_tracks = ['Qatar', 'Abu Dhabi']
    
    for target_short in target_tracks:
        # Find the full track name in the encoder classes
        full_track_name = None
        for cls in le_track.classes_:
            if target_short in cls:
                full_track_name = cls
                break
        
        if not full_track_name:
            print(f"\n⚠️  {target_short} GP not found in training data")
            continue
            
        print(f"\n{'='*70}")
        print(f"🏁 {full_track_name} - Red Bull vs McLaren")
        print(f"{'='*70}")
        
        predictions = predict_constructor_performance(
            model, full_track_name, le_track, le_team, le_compound, df_features
        )
        
        if predictions is not None and len(predictions) > 0:
            print("\n" + "-" * 70)
            print("COMPARISON:")
            print("-" * 70)
            
            for idx, row in predictions.iterrows():
                team_emoji = "🔴" if "Red Bull" in row['Team'] else "🟠"
                winner_emoji = "🏆" if row['IsBestPredicted'] else "  "
                
                print(f"\n{winner_emoji} {team_emoji} {row['Team']}")
                print(f"   Drivers: {row['Drivers']}")
                print(f"   Win Probability: {row['Probability']:.2%}")
                print(f"   Average Lap Time: {row['AvgLapTime']:.3f}s")
                print(f"   Best Lap Time: {row['BestLapTime']:.3f}s")
                if pd.notna(row.get('AvgSector1')):
                    print(f"   Sector Times: S1={row['AvgSector1']:.3f}s | "
                          f"S2={row['AvgSector2']:.3f}s | S3={row['AvgSector3']:.3f}s")
            
            # Calculate advantage
            if len(predictions) >= 2:
                winner = predictions.iloc[0]
                loser = predictions.iloc[1]
                time_diff = loser['AvgLapTime'] - winner['AvgLapTime']
                
                print(f"\n{'='*70}")
                print(f"🏆 WINNER: {winner['Team']} ({winner['Drivers']})")
                print(f"   Advantage: {time_diff:.3f}s faster on average")
                print(f"   Confidence: {winner['Probability']:.2%}")
                print(f"{'='*70}")
        else:
            print(f"\n⚠️  No prediction data available for {track} GP")
    
    print("\n" + "=" * 70)
    print("Analysis Complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()

