# Project 4: Movie Recommendation

#### Mohammad Hassanpour MH57 (team project; Mohammad built the R Shiny app)

#### 2022-12-03

``` r
library(recommenderlab)
library(doBy)
library(formatR)
```

The complete project will include:

1.  The rendering of this Markdown file in HTML containing all necessary
    code to reproduce the reported results.

2.  A web link to a movie recommendation app, e.g., Shiny app, built by
    our team (<https://mohassan.shinyapps.io/movierec/>) and it’s source
    code or submitted as one zip file on Coursera.

## System I: Recommendation based on genres

Two recommendation schemes to recommend films based when provided genre.

1.  Highly rated (Top 5). The films would be sorted by the multiple of
    the minimum of the number of ratings and 100 and the average rating.

2.  Trending (Top 5). This is normally a measure of a recent surge in
    popularity. This is most often measured by period over period
    popularity. We would calculate the ratio of total views in the last
    complete month and the month prior to that.

### MovieLens 1M Data Set

The data set contains about 1,000,209 anonymous ratings of 3,706 movies
made by 6,040 MovieLens users who joined MovieLens in 2000.

## System II: Collaborative recommendation system

UBCF and IBCF reviews.

### Manual User-Based Collaborative Filtering (UBCF) a memory-based approach.

#### Step 1: create m x n Rating Matrix of users vs movies.

- Load the csv data at url below
- name the columns
- create vectors to use to create a data frame then sparse matrix
  - create user and item vectors i and j respectively, adding prefixes u
    and m to their ID’s respectively.
  - create item value (rating) vector
- create a dataframe from the three vector above, where strings are
  treated as factors and so have levels.
- create an efficient sparse matrix using same length integer vectors w
  non-zero matrix entries’ \[r,c\] indices, columns i and j of the
  dataframe and a value vector x.
- use the levels of the user and movie factors as row and column names
- Convert the sparse matrix to a matrix of class ‘realRatingMatrix’.

``` r
myurl = "https://liangfgithub.github.io/MovieData/"
ratings = read.csv(paste0(myurl, 'ratings.dat?raw=true'), 
                   sep = ':',
                   colClasses = c('integer', 'NULL'), 
                   header = FALSE)

colnames(ratings) = c('UserID', 'MovieID', 'Rating', 'Timestamp')

i = paste0('u', ratings$UserID) 
j = paste0('m', ratings$MovieID) 
x = ratings$Rating

tmp = data.frame(i, j, x, stringsAsFactors = T) 

Rmat = sparseMatrix(as.integer(tmp$i), as.integer(tmp$j), x = tmp$x)

rownames(Rmat) = levels(tmp$i)
colnames(Rmat) = levels(tmp$j)

Rmat = new('realRatingMatrix', data = Rmat)

train = Rmat[1:500, ]
test = Rmat[501, ]
```

We have the rating matrix. Next we will:

#### Step 2. Center the rows of the training and test matrices by subtracting the mean from each existing entry of each row. We need to subtract from both train and test because we will be calculating the similarity between the test user and the others.

``` r
data = as(train, "matrix")
user.means = rowMeans(data, na.rm = TRUE)
data = data - user.means

newdata = as(Rmat[501, ], "matrix")
newuser.mean = mean(newdata, na.rm = TRUE)
newdata = newdata - newuser.mean
```

#### Step 3. Calculate the Cosine similarity measure below, between the test user and each training user using only the items (movies) that both users have rated. This creates an m x m matrix **M**, where m is the number of users.

\\\mathrm{m}\_{\text {Cosine }}(\mathrm{x}, \mathrm{y})=\frac{\mathrm{x}
\cdot \mathrm{y}}{\\\mathrm{x}\\\\\mathrm{y}\\}\\

\\\frac{\sum\_{i \in S} x_i y_i}{\sqrt{\sum\_{i \in S} x_i^2}
\sqrt{\sum\_{i \in S} y_i^2}}\\

\\S=\left\\i: x_i\right.\$ and \$\left.y_i \neq N A\right\\\\

``` r
M = rep(0, dim(data)[1])
M = proxy::simil(data, newdata, method = "cosine")
```

The alternative to <proxy::simil> is

``` r
tmp.y = as.vector(newdata)
ind.y = which(!is.na(tmp.y))

for(i in 1:length(M))
{
  tmp.x = data[i, ]
  ind.x = which(!is.na(tmp.x))
  ind = intersect(ind.x, ind.y)
  
  if (length(ind) > 0){
    tmp.x = tmp.x[ind]
    tmp.y = tmp.y[ind]
    M[i] = tmp.x %*% tmp.y / sqrt(sum(tmp.x^2) * sum(tmp.y^2))
    }
}
```

#### Step 4. Transform M’s entries to convert the Cosine measure range \[-1, 1\] to the \[0, 1\] range recommenderLab similarities require using the transformation below to get the similarity matrix S.

\\s = \frac{m}{1} + \frac{1}{2}\\

``` r
sim = (1 + M)/2
```

#### Step 5. Predict the users missing items (movies) ratings by taking a weighted average of the k = 20 nearest neighbors ratings, where items (movies) are weighted by similarity. For an item (movie) \\i_l\\ this is

\\\hat{r}\_{a l}=\frac{1}{\sum\_{i \in \mathcal{N}(a)} s\_{a l}}
\sum\_{i \in \mathcal{N}(a)} s\_{a i} r\_{i l}\\,

where \\N\\ is the user’s neighborhood of k = 20 users.

So for the prediction of the test users \\j\_{th}\\ movie we calculate:

\\ \operatorname{mypred}\[j\]=\frac{\sum\_{i \in S} s_i r\_{i
j}}{\sum\_{i \in S} s_i} \quad \\ S=\left\\i: s_i \text { and } r\_{i j}
\text { not NA }\right\\ \\  
Then we:  
1. Set infinite values to NA 2. Set movies watched by the test_user to
NA 3. Add back the mean of the test_user

``` r
# extract indices of 20 largest similarities.
k.ind = which.maxn(sim, n = 20)
#reduce data and sim to the top 20 sim
data.pr = data[k.ind,]
sim.pr = sim[k.ind]
#sum of similarities will be used in the denom


mypred0 = rep(NA, dim(data)[2])

newdata.na = which(is.na(newdata))

  tmp.s = sim.pr
  ind.s = which(!is.na(tmp.s))
  
for (j in newdata.na) {
  tmp.mj = data.pr[ , j]
  ind.mj = which(!is.na(tmp.mj))
  ind = intersect(ind.mj, ind.s)
  
  candt = data.pr[ind,j] %*% sim.pr[ind] / sum(sim.pr[ind])
  
  if(is.infinite(candt)) mypred0[j] = NA else mypred0[j] = candt
}
  
mypred = (mypred0) + newuser.mean
```

Next, we compare our prediction with the one from recommenderlab.

The last two commands show that: 1. p.UBCF and mypred assign NA to the
same set of movies 2. their non-NA predictions are very close (should be
less than 1e-06).

``` r
recommender.UBCF <- Recommender(train, method = "UBCF",
                                parameter = list(normalize = 'center', 
                                                 method = 'Cosine', 
                                                 nn = 20))

p.UBCF <- predict(recommender.UBCF, test, type="ratings")
p.UBCF <- as.numeric(as(p.UBCF, "matrix"))

sum(is.na(p.UBCF) != is.na(mypred)) ### should be zero
```

    ## [1] 0

``` r
max(abs(p.UBCF - mypred), na.rm = TRUE)  ### should be less than 1e-06 
```

    ## [1] 4.953572e-07

#### Manual Item -Based Collaborative Filtering (IBCF) a model-based approach.

Do the same for IBCF. For IBCF, use the following options:

- `normalize = 'center'`
- `k = 30`: the nearest neighborhood size for items is 30.
- `weighted = TRUE`: (this is the default option) That is, we use
  equation (5) (on page 7) in recommenderlab tutorial
- `method = 'Cosine'`

Again, demonstrate how IBCF predicts the ratings of the 501st user based
on ratings from the first 500 users.

Store your prediction for the 501st user in a vector named mypred. Then
compare your prediction with the one from recommenderlab \` \##### Step
3: Calculate the Cosine similarity measure below, between each items
using only the items (movies) that both users have rated. This creates
an n x n matrix **M**, where n is the number of items.

Produces an n x n matrix.

``` r
M = proxy::simil(data,  method = 'cosine', by_rows = FALSE)
```

##### Step 4. Transform M’s entries to convert the Cosine measure range \[-1, 1\] to the \[0, 1\] range recommenderLab similarities require using the transformation \\S = \frac{m}{1} + \frac{1}{2}\\.

With UBCF our similarity matrix was one vector with k items. With IBCF
we have a k x k similarity matrix.

``` r
S = (1 + M)/2
```

##### Step 5. For each row we keep the 30 largest similarities and set everything else to zero. I create a matrix of zeros with the same dimensions as S, S_mxk. Then I convert S to a matrix from a simil object. Then I have a nested loop. I go through every row in S, I convert the row to a vector so I can use which.maxn to get the indices of the k largest similarities. Then I set the values in S_mxk equal to those in S where the values are among their row’s kNN.

``` r
S_mxk = matrix(NA, dim(S)[1], dim(S)[2])

S = as.matrix(S)

for (i in 1:dim(S)[1]){
   top30 = tail(order(S[i,], decreasing = FALSE, na.last = FALSE), 30)
   for (j in top30){
   S_mxk[i, j] = S[i,j]
  }
}
```

##### Step 6 Predict the users missing items’ (movies) ratings by taking a weighted average of the test/active user’s ratings, weighted by the corresponding row in S. co, where the active/test user’s rating corresponding to the similarity is not missing.

That is:

\\ \hat{r}\_{a l}=\frac{1}{\sum\_{i \in \mathcal{S}(l)} s\_{l i}}
\sum\_{i \in \mathcal{S}(l)} s\_{l i} r\_{a i} \\

We want to predict NA for movies the active/test user has already rated
so we initialize the prediction vector to NA values.

Then if the active/test user has no rating for a movie we predict the
rating as the dot product of the similarity matrix row for that
item/movie and the active (i.e. test) user ratings divided by the sum
the values in the similarity matrix row used in the numerator except
those corresponding to items or movies the active (i.e. test) user did
not rate. All NA values were replace with zeros so if the similarity is
not one of the top k or the user does not have a rating for the
corresponding movie the result will be zero and will not play a role in
the numerator.

``` r
mypred0 = rep(NA, dim(S)[2])
newdata = as(Rmat[501, ], "matrix")

mypred0_num = colSums(t(S_mxk) * as.vector(newdata), na.rm = TRUE)
mypred0_den = rowSums(S_mxk, na.rm = TRUE) #vector 3706 


# 3706 x 1 
mypred = as.vector(mypred0_num / mypred0_den)

mypred[is.nan(mypred) | is.infinite(mypred)] <- NA    # abnormal results
mypred[!is.na(newdata)]<-NA   # already watched movies
```

Next, we compare our prediction with the one from recommenderlab.

The last two commands show that: 1. p.IBCF and mypred assign NA to the
same set of movies 2. their non-NA predictions are very close (should be
less than 1e-06).

``` r
recommender.IBCF <- Recommender(train, method = "IBCF",
                                parameter = list(normalize = 'center', 
                                                 method = 'Cosine', 
                                                 k = 30))

p.IBCF <- predict(recommender.IBCF, test, type="ratings")
p.IBCF <- as.numeric(as(p.IBCF, "matrix"))

## first output: should be less than 10
sum(is.na(p.IBCF) != is.na(mypred))  # 4
```

    ## [1] 4

``` r
## second output: should be less than 10%
mydiff = abs(p.IBCF - mypred) 
sum(mydiff[!is.na(mydiff)] > 1e-6) / sum(!is.na(mydiff)) # 1
```

    ## [1] 1

The first output measures how many mismatches among NA assignments are
between p.IBCF and mypred. You should target to have *less than 10
mismatches*.

The second output measures the percentage of disagreement (difference
bigger than 1e-06) among non-NA predictions. You should target to have
this number *less than 10%*.
