### WSDM27_CFIM

Experiments codes for the paper:

Chaohua Yang, Xiongda Chen, Kailiang Hao, Dugang Liu, Xing Tang, Xiuqiang He, Zhong Ming. CFIM: Conditional Feature Importance Modeling for Multi-Scenario Multi-Task Recommendation

**Please cite our WSDM '27 paper if you use our codes. Thanks!**

### Requirement

See the contents of requirements.txt

### Data Preprocessing

Please download the original data ([KuaiRand-Pure](https://kuairand.com/) and [AliCCP](https://tianchi.aliyun.com/dataset/408)) and place them in the corresponding directory of data.

You can prepare the KuaiRand-Pure data in the following code.

```
# process origin data
python preprocess-kuairand-pure.py

# datatransform
python kuaurand-pure2tf.py
```

### Run

An example of running CFIM Models:
```
# For KuaiRand-Pure
python CFIM3_trainer.py  --dataset 'kuairand-pure' --model 'dnn' 

# For AliCCP
python CFIM2_trainer.py  --dataset 'ali-ccp' --model 'dnn' 
```

If you have any issues or ideas, feel free to contact us (chaohua.ych@gmail.com).