load('raw_data17-Feb-2021 10:30:20.mat')
%%
close all
for i=1:length(replies)
    s = replies{i};
   
    if strcmp(s(5:11), 'MISSING')
        disp(i);
    end
end


for i=1:length(replies)
    s = replies{i};
   %[error(i), frames(i)] = NDIAuroraPoseOrientation_tom(s);
    [error(i), frames(i)] = NDIAuroraPoseOrientation_franci(s);
end

delete = [];

for i=1:length(replies)
    if(~strcmp(frames(i).error_message,'OK'))
        delete = [delete; i];
    end
end

frames(delete) = [];

%%
for i =1:length(frames)
    %quat(i) = UnitQuaternion(Quaternion(frames(i).orientation));
    pos(i,:) = frames(i).pose;
    %T(:,:,i) = [ quat(i).R pos(i,:)'; 0 0 0 1 ];
    %R(:,:,i) = quat(i).R;
end 

%plot(pos); % position will be the output variable
gcf = figure()
scatter3(pos(2:end,1),pos(2:end,2),-pos(2:end,3),'.')
title('robot workspace')
xlabel('X [mm]')
ylabel('Y [mm]')
zlabel('Z [mm]')
axis equal
exportgraphics(gcf,'workspace_w1.png','Resolution',300)
% posr = round(pos);
% figure()
% scatter3(posr(:,1),posr(:,2),posr(:,3),'r')

% 
% pos1 = [];
% pos2 = [];
% j = 1;
% for i = 1:length(frames)
%     if(frames(i).port_status == 63)
%         pos1(j,:) = frames(i).pose;
%         j = j+1;
%     end
% end
% j = 1;
% for i = 1:length(frames)
%     if(frames(i).port_status == 131135)
%         pos2(j,:) = frames(i).pose;
%         j = j+1;
%     end 
% end
% 
% figure()
% subplot(2,1,1)
% scatter3(pos1(:,1),pos1(:,2),pos1(:,3))
% subplot(2,1,2)
% scatter3(pos2(:,1),pos2(:,2),pos2(:,3))
% delete = [];
% 
% for i = 1:length(pos)
%     normp(i) = norm(pos(i,:));
%     if(isoutlier(normp(i))) 
%       delete = [delete;i];
%     end
% end
% pos(delete,:) = [];
inp(delete,:) = [];
out = pos;
save('data.mat','out','inp');
