package {
    import flash.display.Sprite;
    import flash.events.Event;
    import flash.utils.Dictionary;

    public class Test extends Sprite {
        private var batch:Array;
        private var key:Object = {};
        private var idleKey:Object = {};
        private var cache:Dictionary = new Dictionary(true);
        private var frame:int = 0;

        public function Test() {
            cache[key] = true;
            addEventListener(Event.ENTER_FRAME, onFrame);
        }

        private function onFrame(event:Event):void {
            frame++;
            if (frame <= 10) {
                batch = [];
                for (var i:int = 0; i < 16000; i++) {
                    batch.push({});
                }
            } else if (frame == 11) {
                trace("live key: " + cache[key]);
                key = null;
            } else if (frame == 120) {
                for (var entry:* in cache) {
                    trace("key retained");
                }
                cache[idleKey] = "idle key";
                idleKey = null;
            } else if (frame == 180) {
                for each (var value:* in cache) {
                    trace(value);
                }
                removeEventListener(Event.ENTER_FRAME, onFrame);
            }
        }
    }
}
