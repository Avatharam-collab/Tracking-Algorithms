% 
clc
clear
close all

outputVideoFile = 'Pedestrian_video.mp4';   % output video file name

%%Create a VideoWriter object
outputVideo = VideoWriter(outputVideoFile);
outputVideo.FrameRate = 3;

%%Open the VideoWriter
open(outputVideo);

%tic
fname='S1';
gname='G1';
F=dir(fname);
F=char(F.name);
sz=size(F,1)-2;
cd(fname);
str=F(3,:)
I=imread(str);
figure,imshow(I,[]);
cd ..
load my_net_mul_new3;
C=semanticseg(I,my_net_mul_new3);
DD=double(C);
K=mat2gray(DD);
se=strel('disk',2,4);
K=imdilate(K,se);
K=imfill(K,'holes');
figure,imshow(K,[])
% marking ===================        
L=bwlabel(K);
s=regionprops(L, 'boundingbox');
k=1;idx=[];
 for i=1:length(s)
 A(i,:)=s(i).BoundingBox;
  if A(i,4)>=25
     DK(k,:)=A(i,:);
     k=k+1;
     idx=[idx i];
 end
 end
g=insertShape(uint8(I),'rectangle',DK,'Color',{'red'},'LineWidth',2);
figure,imshow(g);
%============================================
% multi object tracking concept starts from here 
imgHeight=size(I,1);                     
imgWidth=size(I,2);    
redBins=16;greenBins=16;blueBins=16; 
NF=10;
for k=1:numel(idx)
 LL=(L==idx(k));
 imshow(LL)
 [ry,rx]=find(LL);                          
 m0=ceil(mean([rx,ry]))' ;    
%  m0(1)=ceil(A(idx(k),1));
%  m0(2)=ceil(A(idx(k),2));
%  m0
 V0=cov([rx,ry]);                               
 V0=correctCov(V0,size(rx,1));   
 q_u=rgbPDF_MMST(double(I),m0(1),m0(2),rx,ry,redBins,greenBins,blueBins);  % calculate the target model
 Cov=V0;                                        
 V0_searchRegion=enlargeCov(Cov,.5);         
 Cov_searchRegion=V0_searchRegion;              
 x_0=m0(1);
 y_0=m0(2);     
 for t=1:NF
 cd(fname);
 str=F(3+t,:);
 PP=imread(str);
 cd ..
[x_0,y_0,CovNew]=mymmst(Cov_searchRegion,PP,q_u,x_0,y_0);
ord{t,k}=[x_0-A(idx(k),3)/2,y_0-A(idx(k),4)/2,A(idx(k),3),A(idx(k),4)];
Cov_searchRegion=enlargeCov(CovNew,.5);     
end
end
FM=dir(gname);
fnm=char(FM.name);
 for pp=1:NF
  str=F(3+pp,:);
  cd(fname);
  PP=imread(str);
  cd ..
  for tt=1:size(DK,1)
  crd(tt,:)=ord{pp,tt};
  end
  pause(0.1)     
 frame=insertShape(uint8(PP),'rectangle',crd,'Color',{'red'},'LineWidth',2); 
  %===============
TF{pp}=frame;
 stt=fnm(pp+3,:);
 cd(gname);
 K=imread(stt);
 cd ..
 L=bwlabel(K);
 s=regionprops(L, 'boundingbox');
 BB=s.BoundingBox;
 for i=1:length(s)
        BB(i,:)=s(i).BoundingBox;  
 end
 frm=insertShape(uint8(frame),'rectangle',BB,'Color',{'green'},'LineWidth',2);
   imshow(frm);
   fmm{pp}=frm;
 end
  
for aa=1:size(TF,2)
 %figure,imshow(TF{aa});
%  GG=getframe; 
%  DG=GG.cdata;
 DG=TF{aa};
 RR=DG(:,:,1);GG=DG(:,:,2);BB=DG(:,:,3);
 [xt,yt] = find(RR == 255 & GG == 0 & BB ==0 );
 timg=zeros(size(PP,1),size(PP,2));
 for ii=1:length(xt)       
          timg(xt(ii),yt(ii))=1;
   end
  TT=imfill(timg,'holes');
  %figure,imshow(TT);
  %=======================
 %figure,imshow(fmm{aa});
 DH=fmm{aa};
 RR=DH(:,:,1);GG=DH(:,:,2);BB=DH(:,:,3);
 [xx,yy] = find(RR == 0 & GG ==255 & BB ==0 );
 rimg=zeros(size(PP,1),size(PP,2));
 for ii=1:length(xx)       
          rimg(xx(ii),yy(ii))=1;
   end
TG=imfill(rimg,'holes');
%figure,imshow(TG);  
[Re(aa),Sp(aa),FPR(aa),FNR(aa),PWC(aa),PR(aa),Fms(aa)] = new_metric(TT,TG);
end 
 

% %finding distance between predicted center and ground truth center 
%  for i=1:NF
%   for j=1:length(s)
%      distance= bb{i,j}-ord{i,j};
%      distance = abs(distance);
%          ED(i) = sqrt(distance(1)*2 + distance(2)*2 + distance(3)*2 + distance(4)*2);
%   end
%  % plot(i,ED(i), '*'); hold on
%  end
% EuclidianDistance = mean(ED);
 
%  %==================== Conventional Mean shift Tracking ========
 

 warning off;
 index_start = 1;
 f_thresh = 0.16;
 max_it = 2;
 kernel_type = 'Gaussian';
 radius = 1;
 for kk=1:numel(idx)
  LL=(L==idx(kk));
 %figure, imshow(LL)
 %[ry,rx]=find(LL); 
 %m0=floor(mean([rx,ry]))';  
  x0=A(idx(kk),1);
  y0=A(idx(kk),2);
  W=A(idx(kk),3);
  H=A(idx(kk),4);
 T=imcrop(I,A(idx(kk),:));
 index_start = 1;
 %figure, imshow(T)
 [k,gx,gy] = Parzen_window(H,W,radius,kernel_type,0);
 [Im,map] = rgb2ind(I,256);
 Lmap = length(map)+1;
 T = rgb2ind(T,map);
 q = Density_estim(T,Lmap,k,H,W,0);
 loss = 0;
 f = zeros(1,(NF-1)*max_it);
 f_indx = 1;
 for t=1:NF
  cd(fname);
  str=F(2+t,:);
  PP=imread(str);
  cd ..
  height=size(PP,1);
  width=size(PP,2);
  I2 = rgb2ind(PP,map); 
  [x,y,loss,f,f_indx] = MeanShift_Tracking(q,I2,Lmap,height,width,f_thresh,max_it,x0,y0,H,W,k,gx,gy,f,f_indx,loss);
  ord{t,kk}=[x,y,A(idx(kk),3),A(idx(kk),4)];
  y0 = y;
  x0 = x; 
  clear I2
 end   
 end
 
 for pp=1:NF  %for individual frames
 str=F(2+pp,:);
 cd(fname);
 PP=imread(str);
 cd ..
 for tt=1:size(DK,1)
 crd(tt,:)=ord{pp,tt};
 end      
 frame2=insertShape(uint8(fmm{pp}),'rectangle',crd,'Color',{'blue'},'LineWidth',2);
 % % save results
    %cd SS6Results
    num=strcat('h', num2str(pp),'.jpg');
    %imwrite(frame2,num);
   % cd ..
  %pause(0.1) 
  %figure, 
  imshow(frame2)
  writeVideo(outputVideo, frame2);  %save tracking video file

 end
 
 %% save tracking video file

%  outputVideoFile = 'Pedestrian_video.mp4';   % video file creator
% 
% %%Create a VideoWriter object
% outputVideo = VideoWriter(outputVideoFile);
% outputVideo.FrameRate = 5;
% 
% %%Open the VideoWriter
% open(outputVideo);
% 
% %%outputVideoFile = 'sofa_video.mp4';  %  output video filename 
% %%outputVideo = VideoWriter(outputVideoFile);   %  VideoWriter object
% %%outputVideo.FrameRate = 3;   % frame rate
% 
% open(outputVideo);   

% for pp = 1:NF
%     frame2 = TF{pp};    % have to change and put final frame 
%     writeVideo(outputVideo, frame2);
% end

close(outputVideo);
disp('Video saved successfully.');







