"""Step 5: fine-tune a cup detector on the verified dataset, then evaluate on test.

Start from COCO weights (they already know 'cup' and 'wine glass'). Use the
resulting best.pt as a `custom:` detector in step 2 to pre-label the next round.

    python 05_train.py --data dataset/data.yaml --model yolo11s.pt --epochs 80 --imgsz 960
"""
import argparse

from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', required=True)
    p.add_argument('--model', default='yolo11s.pt')
    p.add_argument('--epochs', type=int, default=80)
    p.add_argument('--imgsz', type=int, default=960)
    p.add_argument('--batch', type=int, default=8, help='8 fits a Colab T4 at imgsz 960')
    p.add_argument('--name', default='cup_round')
    p.add_argument('--device', default=None)
    args = p.parse_args()

    model = YOLO(args.model)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, patience=20,
                name=args.name, device=args.device, single_cls=True,
                # Bar footage: mild colour/scale jitter, no vertical flips (glasses are never upside down on a table).
                hsv_v=0.5, degrees=0, flipud=0.0, fliplr=0.5, mosaic=1.0, close_mosaic=10)
    best = model.trainer.best
    metrics = YOLO(best).val(data=args.data, split='test', imgsz=args.imgsz, device=args.device)
    print(f'\nbest weights: {best}')
    print(f'test mAP50={metrics.box.map50:.3f} mAP50-95={metrics.box.map:.3f} '
          f'P={metrics.box.mp:.3f} R={metrics.box.mr:.3f}')
    print(f'Next round: python 02_prefilter_and_prelabel.py ... --detector custom:{best}')


if __name__ == '__main__':
    main()
