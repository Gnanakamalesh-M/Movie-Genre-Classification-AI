args <- commandArgs(trailingOnly=TRUE)
if(length(args)<2) stop('Usage: Rscript predict.R model.json "plot text"')
if(!requireNamespace('jsonlite',quietly=TRUE)) stop('Install jsonlite: install.packages("jsonlite")')
m <- jsonlite::fromJSON(args[1],simplifyVector=FALSE); txt <- tolower(paste(args[-1],collapse=' '))
tok <- regmatches(txt,gregexpr('\\b[[:alnum:]_]{2,}\\b',txt,perl=TRUE))[[1]]; terms <- tok
if(length(tok)>1) terms <- c(terms,paste(tok[-length(tok)],tok[-1]))
vocab <- unlist(m$vectorizer$vocabulary); idf <- unlist(m$vectorizer$idf); ids <- as.integer(vocab[terms]); ids <- ids[!is.na(ids)]
counts <- table(ids); x <- numeric(length(idf)); for(n in names(counts)){i<-as.integer(n)+1;x[i]<-(1+log(as.numeric(counts[[n]])))*idf[i]}
norm <- sqrt(sum(x*x)); if(norm>0)x<-x/norm
scores <- vapply(seq_along(m$classes),function(i) sum(unlist(m$weights[[i]])*x)+m$intercepts[[i]],numeric(1))
ord <- order(scores,decreasing=TRUE)[seq_len(min(5,length(scores)))]
for(i in ord) cat(sprintf('%s: %.4f\n',m$classes[[i]],scores[[i]]))
