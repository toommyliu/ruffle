package {
	import flash.display.Bitmap;
	import flash.display.BitmapData;
	import flash.display.MovieClip;
	import flash.display.Sprite;
	import flash.events.Event;
	import flash.system.fscommand;

	public class Test extends MovieClip {
		private var bitmap:Bitmap;
		private var frames:uint = 0;

		public function Test() {
			var bmd:BitmapData = new BitmapData(4, 4, false, 0x000000);
			for (var y:int = 0; y < 4; y++) {
				for (var x:int = 0; x < 4; x++) {
					if ((x + y) % 2 == 0) {
						bmd.setPixel(x, y, 0xFFFFFF);
					}
				}
			}
			bitmap = new Bitmap(bmd);
			bitmap.scaleX = 25;
			bitmap.scaleY = 25;
			var holder:Sprite = new Sprite();
			holder.cacheAsBitmap = true;
			holder.addChild(bitmap);
			addChild(holder);
			addEventListener(Event.ENTER_FRAME, onEnterFrame);
			fscommand("captureImage", "nearest");
		}

		private function onEnterFrame(event:Event):void {
			frames++;
			if (frames == 1) {
				bitmap.smoothing = true;
				fscommand("captureImage", "smoothed");
			}
		}
	}
}
