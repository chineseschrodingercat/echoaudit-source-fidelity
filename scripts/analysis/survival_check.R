# Validate Cox models and a time interaction using event times and Breslow ties.
suppressPackageStartupMessages(library(survival))
argv <- commandArgs(trailingOnly=TRUE)
scratch <- argv[1]
out <- scratch
sv <- read.delim(file.path(scratch, 'surv.tsv'))
nm <- readLines(file.path(scratch,'sids.txt'), encoding="UTF-8")
parents <- read.delim(file.path(scratch,'keep.tsv'),header=FALSE)
f <- file(file.path(scratch,'scores.bin'),'rb')
X <- matrix(readBin(f,'double',nrow(sv)*length(nm),endian='little'),nrow=nrow(sv))
close(f)
stopifnot(ncol(X)==527, all(is.finite(X)), sum(sv$status)==2239)
calc <- function(k) {
 x <- X[,k]
 zz <- X[,as.numeric(parents[k,]),drop=FALSE]
 fit0 <- coxph(Surv(time,status)~x+strata(cancer),sv,ties='breslow',x=TRUE,y=TRUE)
 fit1 <- coxph(Surv(time,status)~x+zz+strata(cancer),sv,ties='breslow',x=TRUE,y=TRUE)
 diag <- cox.zph(fit0,transform='log',global=FALSE)
 diag1 <- cox.zph(fit1,transform='log',global=FALSE)
 other <- cox.zph(fit0,transform='km',global=FALSE)
 getP <- function(m,i=1) 2*pnorm(-abs(coef(m)[i]/sqrt(vcov(m)[i,i])))
 if(k%%25==0) cat(k,'of',length(nm),'\n')
 unname(c(coef(fit0)[1],getP(fit0),coef(fit1)[1],getP(fit1),diag$table[1,'p'],diag1$table[1,'p'],other$table[1,'p']))
}
result <- data.frame(sig_id=nm,do.call(rbind,lapply(seq_along(nm),calc)))
names(result)[2:8] <- c('M0_betaR','M0_PR','M1_betaR','M1_PR','PH_score_log_M0','PH_score_log_M1','PH_score_KM_M0')
result$PH_FDR_log_M0 <- p.adjust(result$PH_score_log_M0,method='BH')
write.csv(result,file.path(out,'S9a_cox_recheck.csv'),row.names=FALSE,fileEncoding='UTF-8')
print(sessionInfo())
