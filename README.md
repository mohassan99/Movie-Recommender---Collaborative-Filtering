# Movie Recommendation System

**Fall 2022 · Team project.** Mohammad Hassanpour ([@mohassan99](https://github.com/mohassan99)) built the R Shiny app.

---

## Overview

Built a personalized movie recommendation engine using the **MovieLens 1M dataset** (~1 million ratings from 6,040 users across 3,706 movies). The system implements two independent recommendation approaches:

1. **Genre-Based Recommendations** — for users with no rating history, the top movies in a chosen genre
2. **Collaborative Filtering** — user-based (UBCF) and item-based (IBCF) collaborative filtering written by hand and checked against the `recommenderlab` package

---

## Live Demo

**[Shiny App → mohassan.shinyapps.io/movierec/](https://mohassan.shinyapps.io/movierec/)**

The app supports both recommendation paths:

| Genre-Based Input | Genre-Based Output |
|---|---|
| ![Genre Input](assets/screenshot_genre_input.png) | ![Genre Output](assets/screenshot_genre_output.png) |

| Rating-Based Input | Rating-Based Output |
|---|---|
| ![Rating Input](assets/screenshot_rating_input.png) | ![Rating Output](assets/screenshot_rating_output.png) |

---

## Rendered Notebook

**[View full analysis →](proj4MovieRecommender_MH.html)** (download and open in a browser) · [Markdown version](proj4MovieRecommender_MH.md)

---

## Repository Structure

```
├── proj4MovieRecommender_MH.Rmd     # Analysis notebook (source)
├── proj4MovieRecommender_MH.html    # Rendered notebook
├── proj4MovieRecommender_MH.md      # Rendered notebook (Markdown)
├── movieRec/
│   ├── ReadMe.txt                   # Shiny app instructions
│   ├── app.R                        # Main Shiny application
│   └── functions/
│       └── helpers.R                # Shiny UI helpers
├── assets/
│   ├── screenshot_genre_input.png
│   ├── screenshot_genre_output.png
│   ├── screenshot_rating_input.png
│   └── screenshot_rating_output.png
└── README.md
```

---

## Methods

### Genre-Based (Cold Start)
- **Notebook:** proposes two schemes, *Highly Rated* (average rating × min(number of ratings, 100), so thinly rated films can't top the list) and *Trending* (ratings in the last complete month ÷ ratings the month before).
- **Shiny app:** ranks movies in the chosen genre by the sum of three ranks: average rating, number of ratings, and average rating date (newer ranks higher).

### Collaborative Filtering
- **UBCF (by hand):** cosine similarity between the test user and training users on co-rated movies, mapped to [0, 1], centered ratings, prediction from the 20 nearest neighbors weighted by similarity. Matches `recommenderlab` exactly on the same NA set, with a maximum difference of 5 × 10⁻⁷.
- **IBCF (by hand):** item-item cosine similarity, 30 nearest items, centered ratings. Close to but not identical with `recommenderlab` (4 NA mismatches; non-NA predictions differ beyond 10⁻⁶).
- **Shiny app:** a pre-trained `recommenderlab` model, loaded from `System2.rda`, returns the top 10 movies for the user's ratings. The `.rda` model files and rating data are not in this repo, so the app runs only from the live link.

---

## Tech Stack

`R` · `recommenderlab` · `reshape2` · `dplyr` · `ggplot2` · `Shiny` · `shinyapps.io`
