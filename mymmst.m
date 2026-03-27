function [x_0,y_0,CovNew,Cov_searchRegion]=mymmst(Cov_searchRegion,PP,q_u,x_0,y_0)
imgHeight=size(PP,1);                      
imgWidth=size(PP,2); 
redBins=16;
greenBins=16;
blueBins=16;

[Ind_searchRegion,Ind_searchRegion_EpanchnikovKernel]=moment2Ellipse(Cov_searchRegion);    
[x_0,y_0,CovNew,BhattCoff,iterations,p_u]=rgbTracking_MMST(double(PP),imgWidth,imgHeight,q_u,x_0,y_0,Ind_searchRegion,Ind_searchRegion_EpanchnikovKernel,2,redBins,greenBins,blueBins);
Cov_searchRegion=enlargeCov(CovNew,5); 