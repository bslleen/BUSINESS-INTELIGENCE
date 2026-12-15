# make all : everything (tables, figures, videos, report)    make test : the tests
.PHONY: all test
all:
	baggage all
test:
	pytest
