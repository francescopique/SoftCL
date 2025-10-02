% generate continuous motor babbling
clear
clc

%

max_input = 100;
min_input = 0;
l_sample = 9999;
eps = 20;

%generate random number between 0-100 ( or set different boundaries)
inp = randi(max_input,[3,1])';
samp = inp;
for a=1:100
    for i =1:100

    % generate random number between -eps, + eps
    d = randi([-eps,eps],[3,1])';


    % add it to old sample 
    samp = samp + d;

    % if q+eps> 100 set it 100
        for j=1:3
            if(samp(j)>max_input)
                samp(j)=max_input;
            end

            % if q-eps<0 set it to 0
            if(samp(j)<min_input)
                samp(j) = min_input;
            end
        end

    inp = [ inp; samp];
    % loop
    end

    for i=1:20
       samp = [0 0 0 ];
       inp = [inp;samp];
    end
end

inp = [zeros(20,3);inp;zeros(20,3)];

plot(inp(1:100,:))
save('input_data_zeros.mat','inp')
