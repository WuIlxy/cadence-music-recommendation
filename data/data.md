# Spotify Songs Dataset Overview

## 1. File Information
- **File name:** spotify_dataset.csv  
- **File format:** CSV (Comma-Separated Values)  
- **Number of rows:** 551443   
- **Number of columns:** 39  
- **Encoding:** UTF-8  
- **Full dataset link:** https://www.kaggle.com/datasets/devdope/900k-spotify

## 2. Data Description
This dataset contains detailed information about tracks available on Spotify, including audio features (such as energy, danceability, and valence), popularity scores, artist names, and release details.  
It can be used for exploratory data analysis (EDA), machine learning tasks such as recommendation systems, and trend analysis across artists or genres.

## 3. Example Data (First 5 Rows)
| Artist(s) | Song                     | Text                                               | Length | Emotion | Genre  | Album         | Release Date      | Key   | Tempo | Loudness (db) | Time signature | Explicit | Popularity | Energy | Danceability | Positiveness | Speechiness | Liveness | Acousticness | Instrumentalness | Good for Party | Good for Work/Study | Good for Relaxation/Meditation | Good for Exercise | Good for Running | Good for Yoga/Stretching | Good for Driving | Good for Social Gatherings | Good for Morning Routine | Similar Artist 1 | Similar Song 1              | Similarity Score 1 | Similar Artist 2 | Similar Song 2             | Similarity Score 2 | Similar Artist 3 | Similar Song 3   | Similarity Score 3 |
|------------|--------------------------|----------------------------------------------------|---------|----------|--------|----------------|-------------------|--------|--------|----------------|----------------|-----------|-------------|---------|---------------|---------------|--------------|-----------|---------------|-------------------|-----------------|----------------------|---------------------------------|--------------------|-------------------|---------------------------|-------------------|-----------------------------|---------------------------|------------------|----------------------------|---------------------|------------------|---------------------------|---------------------|------------------|-----------------|---------------------|
| !!!        | Even When the Waters Cold | Friends told her she was better off at the botto… | 03:47  | sadness  | hip hop | Thr!!!er       | 29th April 2013   | D min | 105    | -6.85db        | 4/4            | No        | 40          | 83      | 71            | 87            | 4            | 16        | 11            | 0              | 0               | 0                    | 0                               | 0                  | 0                 | 0                         | 0                 | 0                           | 0                         | Corey Smith      | If I Could Do It Again      | 0.986061            | Toby Keith       | Drinks After Work          | 0.983719            | Space            | Neighbourhood    | 0.983236            |
| !!!        | One Girl / One Boy        | Well I heard it playing soft from a drunken bar’s… | 04:03  | sadness  | hip hop | Thr!!!er       | 29th April 2013   | A# min| 117    | -5.75db        | 4/4            | No        | 42          | 85      | 70            | 87            | 4            | 32        | 0             | 0              | 0               | 0                    | 0                               | 0                  | 0                 | 0                         | 0                 | 0                           | 0                         | Hiroyuki Sawano  | BRE@TH//LESS                | 0.995409            | When In Rome     | Heaven Knows               | 0.990905            | Justice Crew     | Everybody        | 0.984483            |
| !!!        | Pardon My Freedom         | Oh my god, did I just say that out loud? Should’v… | 05:51  | joy      | hip hop | Louden Up Now  | 8th June 2004     | A Maj | 121    | -6.06db        | 4/4            | No        | 29          | 89      | 71            | 63            | 8            | 64        | 0             | 20             | 0               | 0                    | 0                               | 1                  | 0                 | 0                         | 0                 | 0                           | 0                         | Ricky Dillard    | More Abundantly Medley Live | 0.993176            | Juliet           | Avalon                     | 0.965147            | The Jacksons     | Lovely One       | 0.956752            |
| !!!        | Ooo                       | Remember when I called you on the telephone…       | 03:44  | joy      | hip hop | As If          | 16th October 2015 | A min | 122    | -5.42db        | 4/4            | No        | 24          | 84      | 78            | 97            | 4            | 12        | 12            | 0              | 0               | 0                    | 0                               | 1                  | 0                 | 0                         | 0                 | 0                           | 0                         | Eric Clapton     | Man Overboard               | 0.992749            | Roxette          | Don’t Believe In Accidents | 0.991494            | Tiwa Savage      | My Darlin        | 0.990381            |
| !!!        | Freedom 15                | Calling me like I got something to say…            | 06:00  | joy      | hip hop | As If          | 16th October 2015 | F min | 123    | -5.57db        | 4/4            | No        | 30          | 71      | 77            | 70            | 7            | 10        | 4             | 1              | 0               | 0                    | 0                               | 1                  | 0                 | 0                         | 0                 | 0                           | 0                         | Cibo Matto       | Lint Of Love                | 0.98161             | Barrington Levy  | Better Than Gold           | 0.981524            | Freestyle        | Its Automatic    | 0.981415            |


## 4. Data Columns
| Column Name | Description |
|--------------|-------------|
| Artist(s) | Name(s) of the artist(s) who performed the track |
| song | Title of the song |
| text | Lyrics or textual description associated with the song |
| Length | Duration of the song (e.g., "3:45") |
| emotion | Primary emotion expressed by the song (e.g., happy, sad, energetic, calm) |
| Genre | Musical genre or category (e.g., Pop, Rock, Hip-Hop) |
| Album | Name of the album the track belongs to |
| Release Date | Official release date of the song |
| Key | Musical key of the track (e.g., C, D#, A minor) |
| Tempo | Beats per minute (BPM), indicating song speed |
| Loudness (db) | Overall loudness of the track measured in decibels (dB) |
| Time signature | Rhythmic structure (e.g., 4/4, 3/4) |
| Explicit | Indicates whether the track contains explicit content (True/False) |
| Popularity | Popularity score on Spotify (0–100) |
| Energy | Level of intensity and activity (0.0 = calm, 1.0 = energetic) |
| Danceability | Measure of how suitable the track is for dancing |
| Positiveness | Overall emotional positivity (also known as valence) |
| Speechiness | Measure of spoken words in the track (higher = more speech-like) |
| Liveness | Probability that the track was recorded live |
| Acousticness | Measure of how acoustic the track is (0.0 = not acoustic, 1.0 = highly acoustic) |
| Instrumentalness | Likelihood that the track contains no vocals |
| Good for Party | Binary or score indicating if the track fits party contexts |
| Good for Work/Study | Indicates if the track is suitable for focused work or studying |
| Good for Relaxation/Meditation | Indicates suitability for relaxation or meditation |
| Good for Exercise | Indicates suitability for general workout sessions |
| Good for Running | Indicates suitability for running or jogging |
| Good for Yoga/Stretching | Indicates suitability for yoga or stretching sessions |
| Good for Driving | Indicates suitability for driving or long trips |
| Good for Social Gatherings | Indicates suitability for social or group settings |
| Good for Morning Routine | Indicates suitability for morning or wake-up routines |
| Similar Artist 1 | Most similar artist to the current artist (based on embedding or metadata) |
| Similar Song 1 | Most similar song recommendation (based on feature similarity) |
| Similarity Score 1 | Numerical similarity score (e.g., cosine similarity) for the first recommendation |
| Similar Artist 2 | Second most similar artist |
| Similar Song 2 | Second most similar song recommendation |
| Similarity Score 2 | Similarity score for the second recommendation |
| Similar Artist 3 | Third most similar artist |
| Similar Song 3 | Third most similar song recommendation |
| Similarity Score 3 | Similarity score for the third recommendation |


## 5. Source and Collection
This Dataset was originally collected from Kaggle: https://www.kaggle.com/datasets/devdope/900k-spotify
