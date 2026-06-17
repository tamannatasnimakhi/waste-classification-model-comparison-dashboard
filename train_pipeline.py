"""Training pipeline adapted from the original Colab experiment.
Place dataset-resized.zip in the project root, then run:
python train_pipeline.py --dataset_zip dataset-resized.zip
"""
from pathlib import Path
import argparse, random, shutil, zipfile
import numpy as np
import pandas as pd

def parse_args():
    p=argparse.ArgumentParser(description='Train CNN and MobileNetV2 models for waste image classification.')
    p.add_argument('--dataset_zip', default='dataset-resized.zip')
    p.add_argument('--img_size', type=int, default=224)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--epochs_cnn', type=int, default=15)
    p.add_argument('--epochs_frozen', type=int, default=10)
    p.add_argument('--epochs_finetune', type=int, default=8)
    return p.parse_args()

def main():
    import tensorflow as tf
    from sklearn.utils.class_weight import compute_class_weight
    from sklearn.metrics import classification_report
    from tensorflow.keras import layers, models
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.preprocessing import image_dataset_from_directory
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    args=parse_args(); seed=42
    random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)
    out=Path('outputs'); csv=out/'csv'; models_dir=out/'models'
    csv.mkdir(parents=True, exist_ok=True); models_dir.mkdir(parents=True, exist_ok=True)
    z=Path(args.dataset_zip); base=Path('dataset-resized'); split=Path('data_split')
    if not z.exists(): raise FileNotFoundError('Dataset zip not found. Add dataset-resized.zip or pass --dataset_zip.')
    if base.exists(): shutil.rmtree(base)
    if split.exists(): shutil.rmtree(split)
    with zipfile.ZipFile(z,'r') as ref: ref.extractall()
    classes=sorted([p.name for p in base.iterdir() if p.is_dir() and not p.name.startswith('.')])
    valid=('.jpg','.jpeg','.png','.bmp','.webp')
    records=[]
    for sp in ['train','val','test']:
        for c in classes: (split/sp/c).mkdir(parents=True, exist_ok=True)
    for c in classes:
        imgs=[p for p in (base/c).iterdir() if p.suffix.lower() in valid]
        rng=random.Random(seed); rng.shuffle(imgs); n=len(imgs); tr=int(n*.70); va=int(n*.85)
        for sp, files in {'train':imgs[:tr], 'val':imgs[tr:va], 'test':imgs[va:]}.items():
            for img in files:
                shutil.copy2(img, split/sp/c/img.name); records.append({'filename':img.name,'class':c,'split':sp})
    pd.DataFrame(records).to_csv(csv/'dataset_split_manifest.csv', index=False)
    size=(args.img_size,args.img_size)
    train=image_dataset_from_directory(split/'train', image_size=size, batch_size=args.batch_size, seed=seed, shuffle=True)
    val=image_dataset_from_directory(split/'val', image_size=size, batch_size=args.batch_size, seed=seed, shuffle=False)
    test=image_dataset_from_directory(split/'test', image_size=size, batch_size=args.batch_size, shuffle=False)
    class_names=train.class_names; num_classes=len(class_names)
    labels=[]
    for _,y in train: labels.extend(y.numpy())
    weights=compute_class_weight(class_weight='balanced', classes=np.unique(labels), y=np.array(labels))
    class_weights={int(i):float(w) for i,w in enumerate(weights)}
    AUTOTUNE=tf.data.AUTOTUNE; train=train.prefetch(AUTOTUNE); val=val.prefetch(AUTOTUNE); test=test.prefetch(AUTOTUNE)
    aug=tf.keras.Sequential([layers.RandomFlip('horizontal', seed=seed), layers.RandomRotation(.10, seed=seed), layers.RandomZoom(.10, seed=seed), layers.RandomContrast(.10, seed=seed)])
    def evaluate(model, name):
        y_true=np.concatenate([y.numpy() for _,y in test], axis=0); probs=model.predict(test); y_pred=np.argmax(probs,axis=1)
        rep=classification_report(y_true,y_pred,target_names=class_names,output_dict=True,zero_division=0)
        pd.DataFrame(rep).transpose().to_csv(csv/f'{name}_classification_report.csv')
        return {'model':name,'test_accuracy':rep['accuracy'],'macro_f1':rep['macro avg']['f1-score'],'weighted_f1':rep['weighted avg']['f1-score']}
    results=[]
    cnn=models.Sequential([layers.Input(shape=(args.img_size,args.img_size,3)), aug, layers.Rescaling(1./255), layers.Conv2D(32,3,activation='relu'), layers.MaxPooling2D(), layers.Conv2D(64,3,activation='relu'), layers.MaxPooling2D(), layers.Conv2D(128,3,activation='relu'), layers.MaxPooling2D(), layers.GlobalAveragePooling2D(), layers.Dense(128,activation='relu'), layers.Dropout(.4), layers.Dense(num_classes,activation='softmax')])
    cnn.compile(optimizer=tf.keras.optimizers.Adam(.001), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    cnn.fit(train, validation_data=val, epochs=args.epochs_cnn, class_weight=class_weights, callbacks=[EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True)])
    results.append(evaluate(cnn,'baseline_cnn'))
    base_model=MobileNetV2(input_shape=(args.img_size,args.img_size,3), include_top=False, weights='imagenet'); base_model.trainable=False
    m=models.Sequential([layers.Input(shape=(args.img_size,args.img_size,3)), aug, layers.Lambda(preprocess_input), base_model, layers.GlobalAveragePooling2D(), layers.Dropout(.4), layers.Dense(num_classes,activation='softmax')])
    m.compile(optimizer=tf.keras.optimizers.Adam(.001), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    m.fit(train, validation_data=val, epochs=args.epochs_frozen, class_weight=class_weights, callbacks=[EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)])
    results.append(evaluate(m,'mobilenetv2_frozen'))
    base_model.trainable=True
    for layer in base_model.layers[:120]: layer.trainable=False
    for layer in base_model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization): layer.trainable=False
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    m.fit(train, validation_data=val, epochs=args.epochs_finetune, class_weight=class_weights, callbacks=[EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)])
    results.append(evaluate(m,'mobilenetv2_finetuned'))
    pd.DataFrame(results).to_csv(csv/'final_model_comparison.csv', index=False)
    print('Training complete. Results saved to outputs/csv/final_model_comparison.csv')
if __name__=='__main__': main()
