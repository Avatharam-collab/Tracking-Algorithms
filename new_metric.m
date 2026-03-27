function [Re,Sp,FPR,FNR,PWC,PR,F] = new_metric(M,P)

M=double(im2bw(M));
P=double(im2bw(P));

adde = M + P;
TP = length(find(adde == 2));
TN = length(find(adde == 0));
subtr = M - P;
FP = length(find(subtr == -1));
FN = length(find(subtr == 1));

Re=TP/(TP+FN);
Sp=TN/(TN+FP);
FPR=FP/(FP+TN);
FNR=FN/(TP+FN);
PWC=100*(FN + FP) / (TP + FN + FP + TN);
PR=TP/(TP+FP);
F=(2*PR*Re)/(PR+Re);


