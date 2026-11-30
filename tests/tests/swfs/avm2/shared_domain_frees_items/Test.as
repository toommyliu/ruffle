package {
	import flash.display.Loader;
	import flash.display.Sprite;
	import flash.events.Event;
	import flash.net.URLRequest;
	import flash.system.ApplicationDomain;
	import flash.system.LoaderContext;

	public class Test extends Sprite {
		private var domain:ApplicationDomain = new ApplicationDomain(ApplicationDomain.currentDomain);
		private var kept:Loader = new Loader();
		private var borrower:Loader = new Loader();
		private var pending:int = 5;
		private var frames:int = 0;
		private var garbage:Array;

		public function Test() {
			var context:LoaderContext = new LoaderContext(false, domain);
			var lender:Loader = new Loader();
			lender.contentLoaderInfo.addEventListener(Event.COMPLETE, function(event:Event):void {
				load(borrower, "gamefiles/items/Borrower.swf", context);
			});
			load(lender, "gamefiles/items/Lender.swf", context);
			load(new Loader(), "gamefiles/items/Dropped.swf", context);
			load(kept, "gamefiles/items/Kept.swf", context);
			load(new Loader(), "Other.swf", context);
		}

		private function load(loader:Loader, url:String, context:LoaderContext):void {
			loader.contentLoaderInfo.addEventListener(Event.COMPLETE, onComplete);
			loader.load(new URLRequest(url), context);
		}

		private function onComplete(event:Event):void {
			pending--;
			if (pending == 0) {
				report("loaded");
				addEventListener(Event.ENTER_FRAME, onEnterFrame);
			}
		}

		private function report(when:String):void {
			trace(when + ": Dropped " + domain.hasDefinition("Dropped") + ", Kept " + domain.hasDefinition("Kept") + ", Other " + domain.hasDefinition("Other") + ", Lender " + domain.hasDefinition("Lender") + ", Shared " + domain.hasDefinition("Shared"));
		}

		private function onEnterFrame(event:Event):void {
			garbage = [];
			for (var i:int = 0; i < 20000; i++) {
				garbage.push({i: i});
			}
			frames++;
			if (frames == 60) {
				removeEventListener(Event.ENTER_FRAME, onEnterFrame);
				report("after collections");
				try {
					trace("Borrower: " + Object(borrower.content).describe());
				} catch (error:Error) {
					trace("Borrower: " + error);
				}
			}
		}
	}
}
